import numpy as np
import trimesh
import os
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection, PolyCollection
from matplotlib.tri import Triangulation
from PIL import Image

# 设置PIL允许的最大图像像素限制
Image.MAX_IMAGE_PIXELS = None

# 设置路径
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ALIGNED_MESHES_DIR = os.path.join(BASE_DIR, 'AlignedMeshes')
JAWPLANE_DIR = os.path.join(BASE_DIR, 'JawPlaneOutput')
RESULT_DIR = os.path.join(BASE_DIR, 'ResultJson')

# 确保输出目录存在
os.makedirs(JAWPLANE_DIR, exist_ok=True)

# 牙齿标签映射
tooth_labels = {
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

def load_segmentation_result(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"分割结果文件不存在: {json_path}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    labels = np.array(data['labels']).reshape(-1)
    print(f"成功加载分割结果: {json_path}")
    return labels

def determine_jaw_type_from_filename(filename):
    filename_lower = filename.lower()
    if 'upper' in filename_lower or 'maxilla' in filename_lower or 'top' in filename_lower:
        return 'upper'
    elif 'lower' in filename_lower or 'mandible' in filename_lower or 'bottom' in filename_lower:
        return 'lower'
    else:
        return 'upper'

def load_mesh(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    print(f"成功加载OBJ模型: {file_path}")
    
    if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.compute_vertex_normals()
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.compute_face_normals()
        
    return mesh

def find_tooth_keypoints(mesh, labels, mesh_path):
    vertices = mesh.vertices
    jaw_type = determine_jaw_type_from_filename(mesh_path)
    current_labels = tooth_labels[jaw_type]

    l_incisor_idx = np.where(labels == current_labels['central_incisor_left'])[0]
    r_incisor_idx = np.where(labels == current_labels['central_incisor_right'])[0]

    if len(l_incisor_idx) == 0 or len(r_incisor_idx) == 0:
        raise ValueError("无法找到中切牙顶点，请检查分割结果")

    l_incisor_v = vertices[l_incisor_idx]
    r_incisor_v = vertices[r_incisor_idx]

    l_top = l_incisor_v[np.argmax(l_incisor_v[:, 1])]
    r_top = r_incisor_v[np.argmax(r_incisor_v[:, 1])]
    mid_point = (l_top + r_top) / 2

    l_molar_idx = np.where(labels == current_labels['first_molar_left'])[0]
    r_molar_idx = np.where(labels == current_labels['first_molar_right'])[0]

    if len(l_molar_idx) == 0 or len(r_molar_idx) == 0:
        raise ValueError("无法找到第一磨牙顶点")

    l_molar_point = vertices[l_molar_idx[np.argmax(vertices[l_molar_idx][:, 1])]]
    r_molar_point = vertices[r_molar_idx[np.argmax(vertices[r_molar_idx][:, 1])]]

    return mid_point, l_molar_point, r_molar_point

def calculate_plane_equation(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)
    a, b, c = normal
    d = -np.dot(normal, p1)
    return a, b, c, d, normal

def find_matching_json(base_name, json_folder):
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            if base_name.lower() in file.lower():
                return os.path.join(json_folder, file)
    import re
    base_name_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            file_clean = re.sub(r'[^a-zA-Z0-9]', '', file).lower()
            if base_name_clean in file_clean:
                return os.path.join(json_folder, file)
    return None

def project_mesh_anatomical(mesh, plane_params, keypoints, labels=None, project_only_teeth=False):
    """
    核心投影算法：建立解剖坐标系并计算顶点在平面上的投影
    """
    _, _, _, _, normal = plane_params
    incisor, l_molar, r_molar = keypoints
    
    vertices = mesh.vertices
    faces = mesh.faces
    face_normals = mesh.face_normals
    
    # 过滤非牙齿区域
    if project_only_teeth and labels is not None:
        tooth_vertices_mask = labels != 0
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        print(f"牙列过滤: 原始面数 {len(mesh.faces)} -> 牙列面数 {len(faces)}")
    
    # --- 1. 构建局部坐标系 ---
    origin = incisor
    z_axis = normal
    
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    x_axis = np.cross(y_axis_rough, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    
    # --- 2. 坐标变换 ---
    vec_from_origin = vertices - origin
    
    x_coords = np.dot(vec_from_origin, x_axis)
    y_coords = np.dot(vec_from_origin, y_axis)
    z_coords = np.dot(vec_from_origin, z_axis) # 这里的Z值即为相对于𬌗平面的高度
    
    projected_points_2d = np.column_stack((x_coords, y_coords))
    
    # --- 3. 背面剔除 (Back-face Culling) ---
    # 假设Z轴指向上方，只保留法线向上的面
    face_dots = np.dot(face_normals, normal)
    visible_mask = face_dots > -0.2 
    
    visible_faces = faces[visible_mask]
    visible_face_dots = face_dots[visible_mask]
    
    # --- 4. 深度排序 ---
    v0 = z_coords[visible_faces[:, 0]]
    v1 = z_coords[visible_faces[:, 1]]
    v2 = z_coords[visible_faces[:, 2]]
    face_depths = (v0 + v1 + v2) / 3.0
    
    sort_indices = np.argsort(face_depths)
    sorted_faces = visible_faces[sort_indices]
    sorted_dots = visible_face_dots[sort_indices]
    
    return {
        'points_2d': projected_points_2d,
        'faces': sorted_faces,
        'face_dots': sorted_dots,
        'depths': face_depths[sort_indices],
        'z_coords': z_coords
    }

def generate_depth_map_optimized(projection_result, output_path, dpi=600):
    """
    [最佳实践] 生成高质量深度图
    使用 Gouraud Shading 插值 Z 值，生成平滑且准确的 Height Map
    """
    points_2d = projection_result['points_2d']
    z_coords = projection_result['z_coords']
    faces = projection_result['faces'] # 已经是剔除背面后的面了

    # 提取渲染所需的坐标和数据
    # 注意：tripcolor需要所有相关顶点的坐标
    x = points_2d[:, 0]
    y = points_2d[:, 1]
    z = z_coords

    # 1. 计算合适的 Z 值范围以增强对比度 (Clamping)
    # 我们只关心当前可见面上的顶点的 Z 值范围
    active_indices = np.unique(faces)
    active_z = z[active_indices]
    
    # 排除极端的噪点 (取 1% 到 99% 分位数)
    z_min = np.percentile(active_z, 1)
    z_max = np.percentile(active_z, 99)
    
    # 如果范围太小（平面），强制给一点范围防止除零
    if z_max - z_min < 1.0:
        z_max += 1.0
        z_min -= 1.0

    print(f"深度图 Z范围: Min={z_min:.2f}, Max={z_max:.2f}")

    # 2. 绘图
    # 黑色背景代表深处/无数据
    fig = plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black')
    ax = plt.gca()
    ax.set_facecolor('black')

    # 创建三角剖分对象
    triang = Triangulation(x, y, triangles=faces)

    # 使用 Gouraud 着色进行插值渲染
    # cmap='gray': 值越小越黑(深)，值越大越白(高/近)。符合牙齿高度图习惯(牙尖亮，沟窝深)
    # vmin/vmax: 确保对比度拉伸到整个灰度范围
    collection = ax.tripcolor(triang, z, shading='gouraud', cmap='gray', 
                             vmin=z_min, vmax=z_max, rasterized=True)

    # 3. 设置完全一致的视野范围 (与纹理图对齐)
    active_x = x[active_indices]
    active_y = y[active_indices]
    margin = 5
    ax.set_xlim(active_x.min() - margin, active_x.max() + margin)
    ax.set_ylim(active_y.min() - margin, active_y.max() + margin)

    ax.set_aspect('equal')
    plt.axis('off')

    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()
    
    print(f"深度图已保存: {output_path}")

def main():
    print("===== OBJ模型解剖学深度图生成工具 =====")
    
    try:
        # 1. 资源检查
        if not os.path.exists(ALIGNED_MESHES_DIR):
            raise FileNotFoundError(f"目录不存在: {ALIGNED_MESHES_DIR}")

        obj_files = [f for f in os.listdir(ALIGNED_MESHES_DIR) if f.lower().endswith('.obj')]
        if not obj_files:
            raise FileNotFoundError("未找到OBJ文件")

        # 2. 文件选择
        print("可用的3D模型文件:")
        for i, obj_file in enumerate(obj_files, 1):
            print(f"{i}. {obj_file}")

        while True:
            try:
                choice = int(input("请输入要处理的模型文件编号: ")) - 1
                if 0 <= choice < len(obj_files):
                    selected_obj = obj_files[choice]
                    break
                else:
                    print("无效选择")
            except ValueError:
                print("请输入数字")

        # 3. JSON匹配
        base_name = os.path.splitext(selected_obj)[0]
        json_path = find_matching_json(base_name, RESULT_DIR)
        
        if not json_path:
            json_files = [f for f in os.listdir(RESULT_DIR) if f.lower().endswith('.json')]
            if not json_files:
                raise FileNotFoundError("ResultJson为空")

            print("\n未找到自动匹配的JSON，请手动选择:")
            for i, f in enumerate(json_files, 1):
                print(f"{i}. {f}")

            while True:
                try:
                    c = int(input("请输入JSON编号: ")) - 1
                    if 0 <= c < len(json_files):
                        json_path = os.path.join(RESULT_DIR, json_files[c])
                        break
                    else:
                        print("无效选择")
                except ValueError:
                    print("输入数字")

        print(f"\n正在处理: {selected_obj}")
        print(f"对应标签: {os.path.basename(json_path)}")

        # 4. 数据加载
        mesh_path = os.path.join(ALIGNED_MESHES_DIR, selected_obj)
        mesh = load_mesh(mesh_path)
        labels = load_segmentation_result(json_path)

        if len(labels) != len(mesh.vertices):
            print(f"警告: 顶点数({len(mesh.vertices)}) != 标签数({len(labels)})，执行截断")
            min_len = min(len(mesh.vertices), len(labels))
            labels = labels[:min_len]

        # 5. 计算
        keypoints = find_tooth_keypoints(mesh, labels, mesh_path)
        p1, p2, p3 = keypoints
        a, b, c, d, normal = calculate_plane_equation(p1, p2, p3)
        plane_params = (a, b, c, d, normal)
        print(f"𬌗平面法线: {normal}")

        # 6. 选择范围
        print("\n投影范围选择:")
        print("1. 只投影牙列 (推荐，生成的深度图更清晰)")
        print("2. 投影所有内容 (包含牙龈)")
        while True:
            try:
                projection_choice = int(input("请输入选择: "))
                if projection_choice in [1, 2]:
                    project_only_teeth = (projection_choice == 1)
                    break
                else:
                    print("无效选择，请输入1或2")
            except ValueError:
                print("请输入数字")
        
        # 7. 投影计算
        print("\n正在计算投影与渲染...")
        projection_result = project_mesh_anatomical(mesh, plane_params, keypoints, labels, project_only_teeth)

        # 8. 导出图像
        depth_output = os.path.join(JAWPLANE_DIR, f"{base_name}_depth.png")
        generate_depth_map_optimized(projection_result, depth_output, dpi=600)

        print("\n===== 全部完成 =====")
        print(f"输出目录: {JAWPLANE_DIR}")

    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        input("按回车退出...")

if __name__ == '__main__':
    main()