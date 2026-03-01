import logging
import pandas as pd
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns

"""
TCGA元数据解析器
"""
class TCGAMetadataParser:
    INVALID_VALUES = {'[Not Available]', '[Not Applicable]','[Not Evaluated]','Not Evaluated', '[Unknown]', '', 'nan', 'NaN'} # 无效值标记
    
    def __init__(self, metadata_path: str, adversarial_tasks: List[Dict[str, str]]):
        """
        Args:
            metadata_path: 元数据文件路径
            adversarial_tasks: 对抗训练任务配置列表，每个任务包含：
                - name: 任务名称（用于模型内部标识）
                - metadata_column: 元数据文件中的列名
        """
        self.metadata_path = metadata_path
        
        self.adversarial_tasks = adversarial_tasks
        # 构建需要的列列表
        self.required_columns = ['bcr_patient_barcode']  # 患者ID是必需的
        for task in self.adversarial_tasks:
            col = task['metadata_column']
            if col not in self.required_columns:
                self.required_columns.append(col)
        
        self.patient_labels: Dict[str, Dict[str, int]] = {}
        # 动态存储每个任务的映射和类别数
        self.task_to_id_maps: Dict[str, Dict[str, int]] = {}  # {task_name: {value: id}}
        self.task_num_classes: Dict[str, int] = {}  # {task_name: num_classes}
        
        # 加载并处理数据
        self._load_and_process()
    
    def _is_valid(self, value) -> bool:
        """检查值是否有效"""
        if pd.isna(value):
            return False
        return str(value).strip() not in self.INVALID_VALUES
    
    def _load_and_process(self):
        """加载并处理元数据"""
        df = pd.read_csv(
            self.metadata_path,
            sep='\t',
            skiprows=[1, 2],
            low_memory=False
        )
        df.columns = df.columns.str.strip()

        missing_columns = [col for col in self.required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"元数据文件缺少必需的列: {missing_columns}")
        
        df = df[self.required_columns]
        
        # 1. 初步清洗：去掉包含无效值（NaN等）的行
        # 构建mask：所有任务列和患者ID列都必须有效
        mask = df['bcr_patient_barcode'].apply(self._is_valid)
        for task in self.adversarial_tasks:
            col = task['metadata_column']
            mask = mask & df[col].apply(self._is_valid)
        df = df[mask].reset_index(drop=True)

        # === 过滤稀有类别 ===
        MIN_SAMPLES = 10  # 阈值：少于10个样本的类别将被丢弃
        # 对每个任务过滤稀有类别
        for task in self.adversarial_tasks:
            col = task['metadata_column']
            value_counts = df[col].value_counts()
            valid_values = value_counts[value_counts >= MIN_SAMPLES].index
            df = df[df[col].isin(valid_values)]
        df = df.reset_index(drop=True)

        # 2. 构建每个任务的映射 ID (基于过滤后的数据)
        for task in self.adversarial_tasks:
            col = task['metadata_column']
            task_name = task['name']
            # 获取有效值并排序
            valid_values_list = sorted(df[col].unique())
            value_to_id = {v: i for i, v in enumerate(valid_values_list)}
            num_classes = len(valid_values_list)
            # 存储到动态字典
            self.task_to_id_maps[task_name] = value_to_id
            self.task_num_classes[task_name] = num_classes

        # 3. 构建 patient_id -> labels 字典
        self.patient_labels.clear()
        for _, row in df.iterrows():
            patient_id = str(row['bcr_patient_barcode']).strip()
            labels = {}
            for task in self.adversarial_tasks:
                col = task['metadata_column']
                task_name = task['name']
                value = row[col]
                label_id = self.task_to_id_maps[task_name][value]
                labels[f'{task_name}_id'] = label_id
            self.patient_labels[patient_id] = labels
        
    @staticmethod
    def extract_patient_id(slide_id: str) -> str:
        """
        从 slide_id 提取 patient_id
        Args:slide_id: 完整的slide ID 如 "TCGA-BH-A0HW-01Z-00-DX1.xxx"
        Returns: patient_id: 如 "TCGA-BH-A0HW"
        """
        parts = slide_id.split('-')
        if len(parts) >= 3:
            return '-'.join(parts[:3])
        return slide_id
    
    def get_adversarial_labels(self, slide_or_patient_id: str) -> Optional[Dict[str, int]]:
        """
        获取对抗训练所需的标签
        Args:
            slide_or_patient_id: slide ID 或 patient ID
                - slide ID: "TCGA-BH-A0HW-01Z-00-DX1.xxx"
                - patient ID: "TCGA-BH-A0HW"
        Returns:
            标签字典，格式为 {task_name_id: int, ...}
            例如: {'center_id': 5, 'race_id': 2, 'ethnicity_id': 3}
            如果找不到返回 None
        """
        patient_id = self.extract_patient_id(slide_or_patient_id)
        return self.patient_labels.get(patient_id, None)
    
    def is_valid_labels(self, labels: Optional[Dict[str, int]]) -> bool:
        """
        检查该Slide的标签是否全部有效
        Args:
            labels: get_adversarial_labels 返回的标签字典
        Returns:
            True 如果所有标签都有效，否则 False
        """
        if labels is None:
            return False
        # 检查所有任务的标签是否都有效
        for task in self.adversarial_tasks:
            task_name = task['name']
            label_key = f'{task_name}_id'
            if labels.get(label_key, -1) < 0:
                return False
        return True
    
    def get_num_classes(self) -> Dict[str, int]:
        """
        获取所有对抗训练任务的类别数
        Returns:
            {task_name: num_classes, ...}
            例如: {'center': 40, 'race': 4, 'ethnicity': 10}
        """
        return self.task_num_classes.copy()
    
    def get_all_patient_ids(self) -> List[str]:
        """获取有效患者ID列表"""
        return list(self.patient_labels.keys())
    
    def __repr__(self) -> str:
        task_info = ", ".join([f"{name}={num}" for name, num in self.task_num_classes.items()])
        return (f"TCGAMetadataParser(patients={len(self.patient_labels)}, "
                f"tasks=[{task_info}])")

    def plot_distributions(self, save_path: str = None):
        """
        Args:
            save_path: 如果提供，将图像保存到该路径
        """
        # 从 patient_labels 重建 DataFrame 用于绘图
        data = []
        # 为每个任务构建反向映射 ID 到名称
        id_to_value_maps = {}
        for task in self.adversarial_tasks:
            task_name = task['name']
            id_to_value_maps[task_name] = {v: k for k, v in self.task_to_id_maps[task_name].items()}
        
        for pid, labels in self.patient_labels.items():
            row = {}
            for task in self.adversarial_tasks:
                task_name = task['name']
                label_key = f'{task_name}_id'
                label_id = labels[label_key]
                row[task_name.capitalize()] = id_to_value_maps[task_name][label_id]
            data.append(row)
        
        df_plot = pd.DataFrame(data)
        
        # 绘图：根据任务数量动态创建子图
        num_tasks = len(self.adversarial_tasks)
        fig, axes = plt.subplots(1, num_tasks, figsize=(6*num_tasks, 6))
        if num_tasks == 1:
            axes = [axes]
        
        for idx, task in enumerate(self.adversarial_tasks):
            task_name = task['name']
            ax = axes[idx]
            col_name = task_name.capitalize()
            
            g = sns.countplot(data=df_plot, x=col_name, ax=ax, order=sorted(df_plot[col_name].unique()))
            ax.tick_params(axis='x', rotation=45)
            ax.set_title(f"{col_name} Distribution (N={len(df_plot)})")
            
            # 在柱形图上加数字
            for p in ax.patches:
                height = p.get_height()
                if height > 0:
                    ax.annotate(f"{int(height)}", (p.get_x() + p.get_width() / 2., height), 
                                 ha='center', va='bottom', fontsize=10, color='black', 
                                 xytext=(0, 2), textcoords='offset points')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"分布图已保存到: {save_path}")
        else:
            plt.show()

def load_metadata(metadata_path: str, adversarial_tasks: List[Dict[str, str]]) -> TCGAMetadataParser:
    """便捷函数：加载元数据"""
    return TCGAMetadataParser(metadata_path, adversarial_tasks=adversarial_tasks)
