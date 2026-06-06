import trimesh
import numpy as np
import json
import argparse
import os

def get_jaw_type(filename):
    """从文件名中识别上下颌类型"""
    filename_lower = filename.lower()
    if "upper" in filename_lower:
        return "upper"
    elif "lower" in filename_lower:
        return "lower"
    return None

# 创建命令行参数解析器
parser = argparse.ArgumentParser(description='3D Tooth Model Visualization (No GUI Required)')
parser.add_argument('--mesh_path', type=str, required=True, help='Path to the OBJ mesh file')
parser.add_argument('--pred_json_path', type=str, required=True, help='Path to the prediction JSON file')
parser.add_argument('--output_file', type=str, default='colored_tooth_model.ply', help='Output file path (PLY format)')
args = parser.parse_args()

print(f"正在加载网格模型: {args.mesh_path}")
# 推理阶段会在输出标签前去除重复顶点；可视化必须保持一致。
mesh = trimesh.load_mesh(args.mesh_path, process=False, maintain_order=True)
if isinstance(mesh, trimesh.Scene):
    mesh = mesh.dump(concatenate=True)
if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError(f"无法解析为三角网格: {type(mesh)}")
original_vertex_count = len(mesh.vertices)
mesh.merge_vertices(merge_tex=True, merge_norm=True)
if len(mesh.vertices) != original_vertex_count:
    print(f"网格顶点去重: {original_vertex_count} -> {len(mesh.vertices)}")

print(f"正在加载预测结果: {args.pred_json_path}")
# 加载预测结果JSON文件
with open(args.pred_json_path, 'r') as f:
    pred_data = json.load(f)

# 获取标签数据
print("正在处理标签数据...")
labels = np.array(pred_data['labels']).reshape(-1)

# 确保标签数量与顶点数量匹配
if len(labels) != len(mesh.vertices):
    raise ValueError(
        f"标签数量 ({len(labels)}) 与顶点数量 ({len(mesh.vertices)}) 不匹配"
    )

# 创建颜色映射函数 - 基于标签值生成稳定的RGB颜色
def label_to_color(label):
    # 使用哈希函数确保相同标签总是产生相同的颜色
    import hashlib
    # 将标签转换为字符串并生成哈希值
    hash_obj = hashlib.md5(str(label).encode())
    hash_hex = hash_obj.hexdigest()
    # 使用哈希值的前6位生成RGB颜色
    r = int(hash_hex[0:2], 16) / 255.0
    g = int(hash_hex[2:4], 16) / 255.0
    b = int(hash_hex[4:6], 16) / 255.0
    return [r, g, b]

# 为每个顶点分配颜色
print("正在为顶点着色...")
colors = np.zeros((len(mesh.vertices), 3))
for i in range(len(mesh.vertices)):
    colors[i] = label_to_color(labels[i])

# 直接设置顶点颜色
rgba_colors = np.zeros((len(mesh.vertices), 4), dtype=np.uint8)
rgba_colors[:, :3] = np.clip(colors * 255, 0, 255).astype(np.uint8)
rgba_colors[:, 3] = 255
mesh.visual.vertex_colors = rgba_colors

# 保存为带颜色的PLY文件
output_path = args.output_file
output_dir = os.path.dirname(os.path.abspath(output_path))
os.makedirs(output_dir, exist_ok=True)
mesh.export(output_path)
print(f"带颜色的3D模型已成功保存到: {output_path}")
print("\n使用说明:")
print("1. 下载此PLY文件到您的本地计算机")
print("2. 使用MeshLab、CloudCompare、Blender或其他3D查看器打开")
print("3. 在查看器中可以旋转、缩放模型查看不同角度")
print("4. 不同的牙齿会显示为不同的颜色")

# 仅导出PLY格式文件

# 统计信息
unique_labels = np.unique(labels)
print(f"\n统计信息:")
print(f"- 模型顶点数量: {len(mesh.vertices)}")
print(f"- 模型面数量: {len(mesh.faces)}")
print(f"- 检测到的唯一标签数量: {len(unique_labels)}")
print(f"- 标签值范围: {np.min(unique_labels)} 到 {np.max(unique_labels)}")
