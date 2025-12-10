import numpy as np
import trimesh
import os
import json
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image

# 设置PIL允许的最大图像像素限制
Image.MAX_IMAGE_PIXELS = None

# 设置路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALIGNED_MESHES_DIR = os.path.join(BASE_DIR, 'AlignedMeshes')
RESULT_DIR = os.path.join(BASE_DIR, 'ResultJson')
JAWPLANE_DIR = os.path.join(BASE_DIR, 'JawPlaneOutput')

# 确保输出目录存在
os.makedirs(JAWPLANE_DIR, exist_ok=True)

# 牙齿标签映射
TOOTH_LABEL_MAP = {
    'upper': {
        'central_incisor_left': 11,
        'central_incisor_right': 21,
        'first_molar_left': 16,
        'first_molar_right': 26
    },
    'lower': {
        'central_incisor_left': 31,
        'central_incisor_right': 41,
        'first_molar_left': 36,
        'first_molar_right': 46
    }
}

def load_mesh(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    # process=False 保持顶点顺序与JSON一致
    # maintain_order=True 确保拓扑结构不被破坏
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    
    # 强制计算顶点法线 (Vertex Normals)，这是光滑渲染的关键
    if mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.compute_vertex_normals()
        
    # 计算面法线用于剔除
    if mesh.face_normals is None:
        mesh.compute_face_normals()
        
    print(f"成功加载模型: {os.path.basename(file_path)}")
    return mesh

def load_segmentation_result(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON不存在: {json_path}")

    with open(json_path, 'r') as f:
        data = json.load(f)

    keys = ['labels', 'vertex_labels', 'segmentation']
    for k in keys:
        if k in data:
            return np.array(data[k]).reshape(-1)
            
    for v in data.values():
        if isinstance(v, dict):
            for k in keys:
                if k in v:
                    return np.array(v[k]).reshape(-1)
                    
    raise ValueError("无法解析JSON中的标签数据")

def determine_jaw_type(filename):
    fname = filename.lower()
    if 'lower' in fname or 'mandible' in fname:
        return 'lower'
    return 'upper' 

def get_anatomical_frame_aligned(mesh, labels, filename):
    """
    计算基于解剖标志点的局部坐标系 (Script A 逻辑)
    """
    vertices = mesh.vertices
    jaw_type = determine_jaw_type(filename)
    target_labels = TOOTH_LABEL_MAP[jaw_type]
    
    # 1. 获取索引
    idx_L1 = np.where(labels == target_labels['central_incisor_left'])[0]
    idx_R1 = np.where(labels == target_labels['central_incisor_right'])[0]
    idx_L6 = np.where(labels == target_labels['first_molar_left'])[0]
    idx_R6 = np.where(labels == target_labels['first_molar_right'])[0]

    if len(idx_L1) == 0 or len(idx_R1) == 0:
        raise ValueError("缺少中切牙标签，无法定位坐标系")
    if len(idx_L6) == 0 or len(idx_R6) == 0:
        raise ValueError("缺少第一磨牙标签，无法定位坐标系")

    # 2. 关键点定位 (Highest Y method)
    v_L1 = vertices[idx_L1]
    v_R1 = vertices[idx_R1]
    p_L1_top = v_L1[np.argmax(v_L1[:, 1])]
    p_R1_top = v_R1[np.argmax(v_R1[:, 1])]
    p_incisor = (p_L1_top + p_R1_top) / 2 

    v_L6 = vertices[idx_L6]
    v_R6 = vertices[idx_R6]
    p_L6 = v_L6[np.argmax(v_L6[:, 1])]
    p_R6 = v_R6[np.argmax(v_R6[:, 1])]

    # 3. 坐标系构建
    v1 = p_L6 - p_incisor
    v2 = p_R6 - p_incisor
    z_axis = np.cross(v1, v2)
    z_axis /= np.linalg.norm(z_axis)
    
    molar_mid = (p_L6 + p_R6) / 2
    y_axis_rough = molar_mid - p_incisor
    y_axis_rough /= np.linalg.norm(y_axis_rough)
    
    x_axis = np.cross(y_axis_rough, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    
    origin = p_incisor
    rotation_matrix = np.vstack([x_axis, y_axis, z_axis])
    
    return rotation_matrix, origin

def generate_smooth_normal_map(mesh, labels, rotation_matrix, origin, output_path, dpi=600):
    """
    【核心修改】生成光滑法线图
    使用顶点法线插值代替面法线，消除三角网格感。
    """
    # 1. 筛选有效牙齿面片
    valid_vertex_mask = labels != 0
    face_mask = np.all(valid_vertex_mask[mesh.faces], axis=1)
    
    valid_faces = mesh.faces[face_mask]
    # 注意：我们这里使用几何面法线来进行"剔除"，保证轮廓正确
    valid_geo_face_normals = mesh.face_normals[face_mask]
    
    if len(valid_faces) == 0:
        raise ValueError("没有找到有效的牙齿面片")

    print(f"正在平滑渲染 {len(valid_faces)} 个面片...")

    # 2. 坐标变换 (World -> Local)
    vertices_centered = mesh.vertices - origin
    vertices_transformed = vertices_centered @ rotation_matrix.T
    
    # 3. 法线变换
    # (A) 变换几何面法线 (用于背面剔除)
    geo_face_normals_trans = valid_geo_face_normals @ rotation_matrix.T
    
    # (B) 变换顶点法线 (用于光滑上色)
    # 这是消除网格感的关键：顶点法线蕴含了曲面的平滑信息
    vertex_normals_trans = mesh.vertex_normals @ rotation_matrix.T

    # 4. 背面剔除 (Back-face Culling)
    # 使用几何法线判断，防止错误的剔除
    visible_mask = geo_face_normals_trans[:, 2] > -0.2
    
    render_faces = valid_faces[visible_mask]
    
    # 5. 深度排序 (Painter's Algorithm)
    v0 = vertices_transformed[render_faces[:, 0], 2]
    v1 = vertices_transformed[render_faces[:, 1], 2]
    v2 = vertices_transformed[render_faces[:, 2], 2]
    face_depths = (v0 + v1 + v2) / 3.0
    
    sort_idx = np.argsort(face_depths)
    sorted_faces = render_faces[sort_idx]
    
    # 6. 【关键步骤】计算平滑颜色
    # 不再使用面法线，而是取该面三个顶点法线的平均值
    # 这模拟了 Phong Shading 的颜色计算步骤
    n_v1 = vertex_normals_trans[sorted_faces[:, 0]]
    n_v2 = vertex_normals_trans[sorted_faces[:, 1]]
    n_v3 = vertex_normals_trans[sorted_faces[:, 2]]
    
    # 计算平均法线
    smooth_face_normals = (n_v1 + n_v2 + n_v3) / 3.0
    # 重新归一化 (平均后向量长度会小于1)
    norms = np.linalg.norm(smooth_face_normals, axis=1, keepdims=True)
    # 防止除以0
    norms[norms == 0] = 1.0
    smooth_face_normals /= norms
    
    # 映射到 RGB [0, 1]
    face_colors = (smooth_face_normals + 1.0) / 2.0
    face_colors = np.clip(face_colors, 0, 1)
    
    # 7. 绘图
    # 使用黑色背景增强对比度
    fig = plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black')
    ax = plt.gca()
    
    # 获取顶点坐标 (X, Y)
    polys_verts = vertices_transformed[sorted_faces][:, :, :2]
    
    # 创建集合
    # linewidths=0 和 antialiaseds=False (或 True 配合 edgecolors) 用于消除三角形缝隙
    # 将 edgecolors 设置为 face_colors 可以完美填充三角形之间的微小缝隙
    collection = PolyCollection(
        polys_verts, 
        facecolors=face_colors, 
        edgecolors=face_colors,  # 关键：边缘颜色与面颜色一致，填补缝隙
        linewidths=0.5,          # 微小的线宽，融合边缘
        antialiaseds=True, 
        rasterized=True
    )
    ax.add_collection(collection)
    
    # 8. 设置视野 (保持 Margin=5 确保大小一致)
    all_x = polys_verts[:, :, 0].flatten()
    all_y = polys_verts[:, :, 1].flatten()
    
    margin = 5
    ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
    ax.set_ylim(all_y.min() - margin, all_y.max() + margin)
    
    ax.set_aspect('equal')
    ax.axis('off')
    
    # 保存
    plt.tight_layout(pad=0)
    plt.savefig(output_path, facecolor='black', bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()
    print(f"光滑法线图已保存: {output_path}")

def find_matching_json(base_name, json_folder):
    import re
    json_path = os.path.join(json_folder, base_name + '.json')
    if os.path.exists(json_path):
        return json_path
    base_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    for f in os.listdir(json_folder):
        if f.endswith('.json'):
            f_clean = re.sub(r'[^a-zA-Z0-9]', '', os.path.splitext(f)[0]).lower()
            if base_clean in f_clean or f_clean in base_clean:
                return os.path.join(json_folder, f)
    return None

def main():
    print("===== 高精度法线图生成工具 (光滑去网格版) =====")
    
    try:
        if not os.path.exists(ALIGNED_MESHES_DIR):
            raise FileNotFoundError("AlignedMeshes 目录不存在")
            
        obj_files = [f for f in os.listdir(ALIGNED_MESHES_DIR) if f.lower().endswith('.obj')]
        if not obj_files:
            raise FileNotFoundError("未找到 OBJ 文件")

        print("可用模型:")
        for i, f in enumerate(obj_files, 1):
            print(f"{i}. {f}")
            
        while True:
            try:
                idx = int(input("选择模型编号: ")) - 1
                if 0 <= idx < len(obj_files):
                    selected_obj = obj_files[idx]
                    break
            except ValueError: pass

        base_name = os.path.splitext(selected_obj)[0]
        mesh_path = os.path.join(ALIGNED_MESHES_DIR, selected_obj)

        json_path = find_matching_json(base_name, RESULT_DIR)
        if not json_path:
            jsons = [f for f in os.listdir(RESULT_DIR) if f.endswith('.json')]
            print("未自动匹配到JSON，请手动选择:")
            for i, f in enumerate(jsons, 1):
                print(f"{i}. {f}")
            idx = int(input("选择JSON编号: ")) - 1
            json_path = os.path.join(RESULT_DIR, jsons[idx])

        print(f"正在处理: {selected_obj}")
        
        mesh = load_mesh(mesh_path)
        labels = load_segmentation_result(json_path)

        if len(mesh.vertices) != len(labels):
            print(f"警告: 顶点({len(mesh.vertices)})与标签({len(labels)})长度不一致，执行截断。")
            min_len = min(len(mesh.vertices), len(labels))
            labels = labels[:min_len]

        print("计算解剖坐标系...")
        R, origin = get_anatomical_frame_aligned(mesh, labels, selected_obj)
        
        output_file = os.path.join(JAWPLANE_DIR, f"{base_name}_normal_map_smooth.png")
        generate_smooth_normal_map(mesh, labels, R, origin, output_file)

        print("\n===== 完成 =====")

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        input("按回车退出")

if __name__ == "__main__":
    main()