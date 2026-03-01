# 根据已生成的 h5 坐标提取 WSI 区域并保存为 JPG
import sys
sys.path.append('..')
from pathlib import Path
from tqdm import tqdm
from data.dataset import WSIPatchReader


def get_coord_path(slide_id,h5_dir):
    return h5_dir / f"{slide_id}_patches.h5"

def main():
    wsi_dir = Path("xxx")          # WSI 所在目录
    h5_dir = Path("xxx") # h5 坐标目录
    save_root = Path("xxx")  # 输出 JPG 根目录
    overwrite = False      # 是否覆盖已存在的 jpg

    for slide_path in wsi_dir.rglob("*.svs"):
        slide_id = slide_path.stem
        coord_path = get_coord_path(slide_id,h5_dir)

        out_dir = save_root / slide_id
        out_dir.mkdir(parents=True, exist_ok=True)

        reader = WSIPatchReader(slide_path, coord_path, transform=None, pil=True)

        total_patches = len(reader)
        existing_jpgs = sum(1 for _ in out_dir.glob("*.jpg"))
        if (not overwrite) and existing_jpgs >= total_patches:
            reader.close()
            print(f"[跳过] {slide_id} 已有 {existing_jpgs}/{total_patches} 个文件")
            continue

        for idx in tqdm(range(total_patches), desc=slide_id, unit="patch"):
            jpg_path = out_dir / f"{idx:06d}.jpg"
            if jpg_path.exists() and not overwrite:
                continue
            patch = reader[idx]
            patch.save(jpg_path, quality=95,optimize=True)

        reader.close()
        
        print(f"完成 {slide_id}")

if __name__=='__main__':
    main()

