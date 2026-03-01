"""
MIL注意力网络模型
实现Attention-based Multiple Instance Learning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

class GatedAttention(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=768, dropout=False):
        super(GatedAttention, self).__init__()
        self.attention_a = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh()
        )
        self.attention_b = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid()
        )
        if dropout:
            self.attention_a.add_module('dropout', nn.Dropout(0.35))
            self.attention_b.add_module('dropout', nn.Dropout(0.35))
        self.attention_c = nn.Linear(hidden_dim, 1)

    def forward(self, x, return_raw_attention=False):
        a = self.attention_a(x)
        b = self.attention_b(x)
        A = a.mul(b)
        A = self.attention_c(A) 
        
        activated_A = F.softmax(A, dim=0)
        return (activated_A, A) if return_raw_attention else activated_A

class ABMIL(nn.Module):
    def __init__(self, input_dim=1024, pre_hidden_dim=1024, attn_hidden_dim=768, dropout=True):
        super(ABMIL, self).__init__()
        
        self.input_dim = input_dim
        self.pre_hidden_dim = pre_hidden_dim
        self.attn_hidden_dim = attn_hidden_dim

        # 1. 预处理层 
        self.pre_attn = nn.Sequential(
            nn.Linear(input_dim, pre_hidden_dim),
            nn.LayerNorm(pre_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(pre_hidden_dim, pre_hidden_dim),
            nn.LayerNorm(pre_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        
        # 2. 注意力聚合层 
        self.attn = GatedAttention(
            input_dim=pre_hidden_dim, 
            hidden_dim=attn_hidden_dim, 
            dropout=dropout
        )

    def _forward_single(self,x,return_attention):
        # 特征转换
        h = self.pre_attn(x)  # [N, hidden_dim]
        
        # 注意力聚合
        attention = self.attn(h)  # [N, 1], [hidden_dim]
        H = h * attention
        slide_embedding = torch.sum(H, dim=0)

        if return_attention:
            return slide_embedding,attention
        return slide_embedding,None

    def forward(self, x, bag_sizes=None, return_attention=False):
        """
        前向传播（优化版：支持批量处理）
        Args:
            x: 输入特征
               - 如果是3D: [batch_size, bag_size, feature_dim] (批量处理，可能有padding)
               - 如果是2D: [bag_size, feature_dim] (单个样本)
            bag_sizes: 每个bag的实际大小 [batch_size]，用于mask掉padding
            return_attention: 是否返回注意力权重
        Returns:
            slide_embeddings: slide级别的embedding
            attention: 注意力权重（如果return_attention=True）
        """
        # 处理batch维度
        if x.dim() == 3:
            # 批量处理: [batch_size, bag_size, feature_dim]
            batch_size, bag_size, _ = x.size()
            # print("test",bag_sizes)
            # 批量特征转换
            h = self.pre_attn(x)  # [batch_size, bag_size, hidden_dim]
            
            # 批量注意力计算 - 每个样本独立计算softmax
            # 计算注意力分数
            h_flat = h.view(-1, h.size(-1))  # [batch_size*bag_size, hidden_dim]
            a = self.attn.attention_a(h_flat)  # [batch_size*bag_size, attn_hidden_dim]
            b = self.attn.attention_b(h_flat)  # [batch_size*bag_size, attn_hidden_dim]
            A = a.mul(b)
            A = self.attn.attention_c(A)  # [batch_size*bag_size, 1]
            A = A.view(batch_size, bag_size, 1)  # [batch_size, bag_size, 1]
            
            # 如果提供了bag_sizes，创建mask来mask掉padding
            if bag_sizes is not None:
                # 创建mask: [batch_size, bag_size, 1]
                mask = torch.arange(bag_size, device=x.device).unsqueeze(0).unsqueeze(2)  # [1, bag_size, 1]
                mask = mask < bag_sizes.unsqueeze(1).unsqueeze(2)  # [batch_size, bag_size, 1]
                # 将padding位置的注意力分数设为负无穷大（使用一个很大的负数而不是-inf，提高数值稳定性）
                A = A.masked_fill(~mask, -1e9)
            
            # 对每个样本分别计算softmax（转为float32提高稳定性）
            attention = F.softmax(A.float(), dim=1).type_as(A)  # [batch_size, bag_size, 1]
            
            # 注意力加权聚合
            H = h * attention  # [batch_size, bag_size, hidden_dim]
            slide_embeddings = torch.sum(H, dim=1)  # [batch_size, hidden_dim]
            
            if return_attention:
                return slide_embeddings, attention
            return slide_embeddings, None
        else:
            # 单个样本处理: [bag_size, feature_dim]
            return self._forward_single(x, return_attention)



class ABMILDownstreamClassifier(nn.Module):
    def __init__(self, aggregator_model, num_classes):
        super(ABMILDownstreamClassifier, self).__init__()
        self.backbone = aggregator_model
        feature_dim = self.backbone.pre_hidden_dim 
        # 定义分类头
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, bags, bag_sizes=None, return_attention=False):
        """
        前向传播
        Args:
            bags: 输入特征 [batch_size, bag_size, input_dim] 或 [bag_size, input_dim]
            bag_sizes: 每个bag的实际大小 [batch_size]
            return_attention: 是否返回注意力权重
        Returns:
            logits: 分类logits
            attn: 注意力权重（如果return_attention=True）
        """
        slide_emb, attn = self.backbone(bags, bag_sizes, return_attention)
        logits = self.classifier(slide_emb)
        
        if return_attention:
            return logits, attn
        return logits
        

def build_mil_model(config,logger,input_dim=1024, num_classes=7):

    pre_attn_dim = config['mil'].get('pre_attn_dim',1024) 
    attn_hidden_dim = config['mil'].get('attn_hidden_dim',768)
    logger.info(f"pre_attn_dim: {pre_attn_dim}")
    logger.info(f"attn_hidden_dim: {attn_hidden_dim}")
    aggregator_model = ABMIL(input_dim,pre_attn_dim,attn_hidden_dim=attn_hidden_dim,dropout=True)
    return ABMILDownstreamClassifier(
        aggregator_model,
        num_classes,
    )


if __name__ == "__main__":
    # 测试模型
    print("测试 AttentionMIL 模型...")
    # model = build_mil_model(1536,7)
    # x = torch.randn(100, 1536, 1024)  # 100个patches, 每个1536维
    # logits, attention = model(x, return_attention=True)
    # print(f"  输入形状: {x.shape}")
    # print(f"  输出logits形状: {logits.shape}")
    # print(f"  注意力权重形状: {attention.shape}")