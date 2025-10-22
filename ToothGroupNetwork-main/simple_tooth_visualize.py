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
# 使用trimesh直接加载OBJ文件
mesh = trimesh.load(args.mesh_path)

print(f"正在加载预测结果: {args.pred_json_path}")
# 加载预测结果JSON文件
with open(args.pred_json_path, 'r') as f:
    pred_data = json.load(f)

# 获取标签数据
print("正在处理标签数据...")
labels = np.array(pred_data['labels']).reshape(-1)

# 确保标签数量与顶点数量匹配
if len(labels) != len(mesh.vertices):
    print(f"警告: 标签数量 ({len(labels)}) 与顶点数量 ({len(mesh.vertices)}) 不匹配!")
    # 如果不匹配，尝试重复或截断标签数组
    if len(labels) > len(mesh.vertices):
        labels = labels[:len(mesh.vertices)]
    else:
        # 如果标签数量少于顶点数量，重复标签
        repeated_labels = np.tile(labels, len(mesh.vertices) // len(labels) + 1)
        labels = repeated_labels[:len(mesh.vertices)]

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

# 检查是否为upper jaw，如果是则对顶点颜色应用z轴反方向处理
filename = os.path.basename(args.mesh_path)
jaw_type = get_jaw_type(filename)
if jaw_type == "upper":
    print(f"对{filename}进行z轴反方向染色处理")
    # 创建临时网格副本用于保存
    output_mesh = mesh.copy()
    # 对顶点进行z轴反方向处理
    output_mesh.vertices[:, 2] = -output_mesh.vertices[:, 2]
    # 设置顶点颜色
    output_mesh.visual.vertex_colors = colors
else:
    # 直接设置顶点颜色
    mesh.visual.vertex_colors = colors
    output_mesh = mesh

# 保存为带颜色的PLY文件
output_path = args.output_file
output_mesh.export(output_path)
print(f"带颜色的3D模型已成功保存到: {output_path}")
print("\n使用说明:")
print("1. 下载此PLY文件到您的本地计算机")
print("2. 使用MeshLab、CloudCompare、Blender或其他3D查看器打开")
print("3. 在查看器中可以旋转、缩放模型查看不同角度")
print("4. 不同的牙齿会显示为不同的颜色")

# 可选：导出为ASCII STL格式（如果需要）
stl_output = os.path.splitext(output_path)[0] + '.stl'
output_mesh.export(stl_output, file_type='stl_ascii')
print(f"\n也已保存为STL格式: {stl_output}")

# 统计信息
unique_labels = np.unique(labels)
print(f"\n统计信息:")
print(f"- 模型顶点数量: {len(mesh.vertices)}")
print(f"- 模型面数量: {len(mesh.faces)}")
print(f"- 检测到的唯一标签数量: {len(unique_labels)}")
print(f"- 标签值范围: {np.min(unique_labels)} 到 {np.max(unique_labels)}")