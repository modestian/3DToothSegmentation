import os
import sys
import argparse
import trimesh
import trimesh.smoothing
import numpy as np
import logging
import shutil

# 获取脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 获取项目主目录
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_argparse():
    parser = argparse.ArgumentParser(description='对 ConvertedOBJ 目录中的 OBJ 文件进行去噪(平滑)处理')
    parser.add_argument('--all', action='store_true', help='处理目录中所有 OBJ 文件')
    parser.add_argument('--file', type=str, help='指定单个要处理的文件名')
    parser.add_argument('--iterations', type=int, default=3, help='拉普拉斯平滑迭代次数，默认 3')
    parser.add_argument('--lamb', type=float, default=0.5, help='平滑系数 (0.0-1.0)，越大越平滑，默认 0.5')
    # 修改建议：将默认阈值调大，或者根据模型尺度手动指定
    parser.add_argument('--threshold', type=float, default=0.5, help='最大顶点位移阈值，超过此距离的移动将被还原，建议设为 0.1 到 1.0 (如果单位是mm)')
    parser.add_argument('--overwrite', action='store_true', help='是否覆盖原文件')
    return parser

def load_mesh(file_path):
    """加载网格"""
    try:
        # process=False 保持原始数据，但如果原模型法线有问题，导出时可能需要重算
        mesh = trimesh.load(file_path, process=False) 
        if isinstance(mesh, trimesh.Scene):
            logger.info("检测到 Scene，正在合并为单个 Mesh...")
            mesh = trimesh.util.concatenate(mesh.dump())
        return mesh
    except Exception as e:
        logger.error(f'加载失败 {file_path}: {e}')
        return None

def denoise_mesh(mesh, iterations=3, lamb=0.5, threshold=0.1):
    """
    使用拉普拉斯平滑进行去噪
    """
    try:
        logger.info(f"开始去噪: 顶点数 {len(mesh.vertices)}, 迭代 {iterations} 次, 阈值 {threshold}")
        
        # 1. 备份原始顶点位置
        original_vertices = mesh.vertices.copy()
        
        # 2. 执行拉普拉斯平滑
        trimesh.smoothing.filter_laplacian(mesh, lamb=lamb, iterations=iterations)
        
        # 3. 计算位移并应用阈值限制
        current_vertices = mesh.vertices
        displacement = current_vertices - original_vertices
        dist = np.linalg.norm(displacement, axis=1)
        
        mask_over_threshold = dist > threshold
        count_restored = np.sum(mask_over_threshold)
        
        if count_restored > 0:
            percentage = (count_restored / len(mesh.vertices)) * 100
            logger.info(f"  - 阈值保护: {count_restored} ({percentage:.2f}%) 个顶点位移 > {threshold}，已还原")
            # 还原这些顶点
            mesh.vertices[mask_over_threshold] = original_vertices[mask_over_threshold]
        
        # 4. 【关键修改】重新计算法线
        # trimesh 没有 compute_vertex_normals 方法
        # 将缓存设为 None，下次导出或访问时会自动重新计算
        mesh.face_normals = None
        mesh.vertex_normals = None 
        
        # 如果需要立即强制生成（防止导出时没法线），可以访问一次属性
        _ = mesh.vertex_normals
        
        return mesh
    except Exception as e:
        logger.error(f'去噪算法出错: {e}')
        # 出错时返回 None 或返回原 mesh，这里返回 None 中断流程
        return None

def process_file(file_path, output_dir, args):
    if not os.path.exists(file_path):
        logger.error(f'文件不存在: {file_path}')
        return False
    
    mesh = load_mesh(file_path)
    if mesh is None:
        return False
    
    # 去噪
    mesh = denoise_mesh(mesh, iterations=args.iterations, lamb=args.lamb, threshold=args.threshold)
    if mesh is None:
        return False
        
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_file_name = f"{base_name}_denoised.obj"
    output_path = os.path.join(output_dir, output_file_name)
    
    try:
        # 导出时包含法线，设置成false
        mesh.export(output_path, include_normals=False)
        logger.info(f'保存成功: {output_path}')
        return True
    except Exception as e:
        logger.error(f'保存失败: {e}')
        return False

def main():
    parser = setup_argparse()
    args = parser.parse_args()
    
    input_dir = os.path.join(PROJECT_ROOT, 'ConvertedOBJ')
    
    if args.overwrite:
        output_dir = input_dir
        logger.warning("注意：将覆盖原始文件！")
    else:
        output_dir = os.path.join(PROJECT_ROOT, 'DenoisedOBJ')
    
    if not os.path.exists(input_dir):
        logger.error(f'输入目录不存在: {input_dir}')
        sys.exit(1)

    if args.file:
        input_file_path = os.path.join(input_dir, args.file)
        logger.info(f"处理单个文件: {input_file_path}")
        if process_file(input_file_path, output_dir, args):
            logger.info("单个文件处理成功")
        else:
            logger.error("单个文件处理失败")
            sys.exit(1)
    elif args.all:
        files = [f for f in os.listdir(input_dir) if f.lower().endswith('.obj')]
        if not files:
            logger.warning("目录为空")
            sys.exit(0)
            
        success = 0
        for f in files:
            if process_file(os.path.join(input_dir, f), output_dir, args):
                success += 1
        logger.info(f"批量处理完成: {success}/{len(files)}")
    else:
        parser.print_help()

if __name__ == '__main__':
    main()