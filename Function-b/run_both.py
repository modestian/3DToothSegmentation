#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量运行深度图和法线图生成工具
功能：
1. 提供一次键盘输入，同时运行两个工具
2. 避免重复输入相同的文件选择
3. 确保两个工具使用相同的模型和参数
"""

import os
import sys
import subprocess

# 设置项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUNCTION_B_DIR = os.path.join(PROJECT_ROOT, 'Function-b')
ALIGNED_MESHES_DIR = os.path.join(PROJECT_ROOT, 'AlignedMeshes')

def list_files_in_directory(directory, extensions):
    """列出指定目录中所有符合扩展名的文件"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"目录不存在，已创建: {directory}")
        return []
    
    matched_files = []
    for file in os.listdir(directory):
        if os.path.isfile(os.path.join(directory, file)):
            ext = os.path.splitext(file)[1].lower()
            if ext in extensions:
                matched_files.append(file)
    # 按文件名字母顺序排序
    matched_files.sort()
    return matched_files

def select_file(title, directory, extensions):
    """从指定目录列出的文件中选择"""
    files = list_files_in_directory(directory, extensions)
    if not files:
        print(f"{directory}目录中没有找到符合要求的文件")
        return None
    
    print(f"\n{title}：")
    for i, file in enumerate(files, 1):
        print(f"{i}. {file}")
    
    while True:
        try:
            choice = input(f"请输入选择的编号 (1-{len(files)}): ").strip()
            if not choice: return None
            index = int(choice) - 1
            if 0 <= index < len(files):
                selected_file = os.path.join(directory, files[index])
                print(f"选择了: {selected_file}")
                return selected_file
            else:
                print("无效的编号")
        except ValueError:
            print("请输入有效的数字")

def run_tool(tool_name, tooth_file, eden_file):
    """运行指定的工具并提供输入"""
    tool_path = os.path.join(FUNCTION_B_DIR, tool_name)
    if not os.path.exists(tool_path):
        print(f"错误: 找不到工具文件 {tool_path}")
        return False
    
    print(f"\n=== 运行 {tool_name} ===")
    try:
        # 运行工具并提供命令行参数
        result = subprocess.run(
            [sys.executable, tool_path, '--tooth', tooth_file, '--eden', eden_file],
            capture_output=True,
            text=True
        )
        
        # 打印输出
        print(result.stdout)
        if result.stderr:
            print(f"错误输出: {result.stderr}")
        
        return result.returncode == 0
    except Exception as e:
        print(f"运行工具时出错: {e}")
        return False

def main():
    print("===== 批量运行深度图和法线图生成工具 =====")
    print("功能：一次输入，同时生成深度图和法线图")
    print()
    
    # 1. 选择牙列模型
    tooth_file = select_file(
        title="选择牙列模型 (tooth aligned)",
        directory=ALIGNED_MESHES_DIR,
        extensions=[".obj"]
    )
    if not tooth_file: return
    
    # 2. 选择无牙颌模型
    eden_file = select_file(
        title="选择无牙颌模型 (eden aligned)",
        directory=ALIGNED_MESHES_DIR,
        extensions=[".obj"]
    )
    if not eden_file: return
    
    # 3. 运行深度图工具
    depth_tool = "depth_maps_both.py"
    print("\n运行深度图生成工具...")
    run_tool(depth_tool, tooth_file, eden_file)
    
    # 4. 运行法线图工具
    normal_tool = "normal_maps_both.py"
    print("\n运行法线图生成工具...")
    run_tool(normal_tool, tooth_file, eden_file)
    
    print("\n===== 批量运行完成 =====")
    print("深度图和法线图已生成")

if __name__ == '__main__':
    main()