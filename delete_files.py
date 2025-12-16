#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件清理工具
功能：删除指定目录中除了.gitkeep以外的所有文件，但不删除文件夹
"""

import os
import shutil

# 设置要清理的目录列表
CLEANUP_DIRS = [
    "ConvertedOBJ",
    "AlignedMeshes",
    "Input",
    "ResultJson",
    "JawPlaneOutput"
]

def clean_directory(directory_path):
    """清理目录中除了.gitkeep以外的所有文件"""
    if not os.path.exists(directory_path):
        print(f"目录不存在: {directory_path}")
        return
    
    print(f"\n正在清理目录: {directory_path}")
    
    # 遍历目录中的所有条目
    for item in os.listdir(directory_path):
        item_path = os.path.join(directory_path, item)
        
        # 检查是否是文件且不是.gitkeep
        if os.path.isfile(item_path) and item != ".gitkeep":
            try:
                os.remove(item_path)
                print(f"删除文件: {item}")
            except Exception as e:
                print(f"删除文件失败 {item}: {e}")
        # 如果是文件夹，不做任何处理（不删除文件夹）
        elif os.path.isdir(item_path):
            print(f"跳过文件夹: {item}")

def main():
    print("===== 文件清理工具 =====")
    print("功能：删除指定目录中除了.gitkeep以外的所有文件")
    print("注意：不会删除任何文件夹")
    print()
    
    for dir_path in CLEANUP_DIRS:
        clean_directory(dir_path)
    
    print("\n===== 清理完成 =====")

if __name__ == "__main__":
    main()
