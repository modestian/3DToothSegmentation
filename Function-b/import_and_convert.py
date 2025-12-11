#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
导入并处理三维模型脚本
功能：
1. 导入一个无牙颌模型和一个牙列模型
2. 转换为.obj文件格式
3. 保存到ConvertedOBJ目录
"""

import os
import sys
import trimesh

# 设置项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'ConvertedOBJ')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 支持的文件格式
SUPPORTED_FORMATS = ['.obj', '.stl', '.ply', '.off', '.gltf', '.glb', '.3ds', '.dae']

def list_files_in_input():
    """
    列出Input目录中所有支持的模型文件
    """
    input_dir = os.path.join(PROJECT_ROOT, 'Input')
    
    # 检查Input目录是否存在
    if not os.path.exists(input_dir):
        os.makedirs(input_dir)
        print(f"Input目录不存在，已创建: {input_dir}")
        return []
    
    # 获取Input目录中所有支持格式的文件
    supported_files = []
    for file in os.listdir(input_dir):
        if os.path.isfile(os.path.join(input_dir, file)):
            ext = os.path.splitext(file)[1].lower()
            if ext in SUPPORTED_FORMATS:
                supported_files.append(file)
    
    return supported_files

def select_file_from_list(title="选择文件"):
    """
    从Input目录列出的文件中选择
    """
    files = list_files_in_input()
    
    if not files:
        print("Input目录中没有找到支持的模型文件")
        print(f"请将模型文件放入: {os.path.join(PROJECT_ROOT, 'Input')}")
        return None
    
    print(f"\n{title}：")
    print(f"Input目录下找到 {len(files)} 个支持的文件：")
    for i, file in enumerate(files, 1):
        print(f"{i}. {file}")
    
    # 让用户选择
    while True:
        try:
            choice = input(f"请输入选择的编号 (1-{len(files)}): ").strip()
            if not choice:
                print("未选择文件")
                return None
            
            index = int(choice) - 1
            if 0 <= index < len(files):
                selected_file = os.path.join(PROJECT_ROOT, 'Input', files[index])
                print(f"选择了: {selected_file}")
                return selected_file
            else:
                print(f"无效的编号，请输入1-{len(files)}之间的数字")
        except ValueError:
            print("请输入有效的数字")
        except KeyboardInterrupt:
            print("\n操作取消")
            return None

def import_and_convert_model(file_path, output_name):
    """
    导入三维模型并转换为.obj格式
    """
    try:
        print(f"正在导入模型: {file_path}")
        
        # 使用trimesh加载模型
        mesh = trimesh.load(file_path)
        
        # 如果是Scene对象，合并为单个网格
        if isinstance(mesh, trimesh.Scene):
            print("检测到Scene对象，正在合并为单网格...")
            mesh = mesh.dump(concatenate=True)
        
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"无法解析为Trimesh对象: {type(mesh)}")
        
        # 保存为.obj文件
        output_path = os.path.join(OUTPUT_DIR, f"{output_name}.obj")
        mesh.export(output_path)
        
        print(f"成功转换为: {output_path}")
        print(f"顶点数: {len(mesh.vertices)}, 面数: {len(mesh.faces)}")
        
        return output_path
        
    except Exception as e:
        print(f"导入或转换失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    print("===== 三维模型导入与转换工具 =====")
    print("支持格式:", ", ".join(SUPPORTED_FORMATS))
    print()
    
    # 选择无牙颌模型
    print("1. 选择无牙颌模型 (upper jaw eden)")
    eden_file = select_file_from_list(title="选择无牙颌模型 (upper jaw eden)")
    if not eden_file:
        print("未选择无牙颌模型，程序退出")
        return
    
    # 选择牙列模型
    print("\n2. 选择牙列模型 (upper jaw tooth)")
    tooth_file = select_file_from_list(title="选择牙列模型 (upper jaw tooth)")
    if not tooth_file:
        print("未选择牙列模型，程序退出")
        return
    
    print("\n正在处理模型...")
    
    # 转换无牙颌模型
    eden_output = import_and_convert_model(eden_file, "upper_jaw_eden")
    if not eden_output:
        print("无牙颌模型处理失败")
        return
    
    # 转换牙列模型
    tooth_output = import_and_convert_model(tooth_file, "upper_jaw_tooth")
    if not tooth_output:
        print("牙列模型处理失败")
        return
    
    print("\n===== 处理完成 =====")
    print(f"无牙颌模型: {eden_output}")
    print(f"牙列模型: {tooth_output}")

if __name__ == "__main__":
    main()