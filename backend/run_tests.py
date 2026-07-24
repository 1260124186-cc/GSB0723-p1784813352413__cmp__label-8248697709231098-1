#!/usr/bin/env python3
"""
自动化测试脚本
运行所有单元测试并生成报告

使用方法:
    python3 run_tests.py              # 运行所有测试
    python3 run_tests.py --verbose    # 详细输出
    python3 run_tests.py --coverage   # 带覆盖率报告
    python3 run_tests.py --html       # 生成HTML报告
"""

import subprocess
import sys
import os
from pathlib import Path


def run_tests(verbose=False, coverage=False, html_report=False):
    """运行测试"""
    # 确保在backend目录下运行
    backend_dir = Path(__file__).parent
    os.chdir(backend_dir)
    
    # 构建pytest命令 - 使用 sys.executable 确保跨平台兼容
    cmd = [sys.executable, "-m", "pytest", "tests/"]
    
    if verbose:
        cmd.append("-v")
    else:
        cmd.append("-v")  # 默认也使用详细模式
    
    # 显示简短的错误追踪
    cmd.append("--tb=short")
    
    # 显示测试持续时间
    cmd.append("--durations=10")
    
    if coverage:
        cmd.extend(["--cov=src", "--cov-report=term-missing"])
        if html_report:
            cmd.append("--cov-report=html")
    
    if html_report and not coverage:
        cmd.extend(["--html=test_report.html", "--self-contained-html"])
    
    print("=" * 60)
    print("Non-Differentiable Neural Network RL System - Automated Tests")
    print("=" * 60)
    print(f"\n运行命令: {' '.join(cmd)}\n")
    print("-" * 60)
    
    # 运行测试
    result = subprocess.run(cmd, cwd=backend_dir)
    
    print("-" * 60)
    
    if result.returncode == 0:
        print("\n[PASSED] All tests passed!")
        print("[通过] 所有测试通过!")
    else:
        print(f"\n[FAILED] Tests failed (exit code: {result.returncode})")
        print(f"[失败] 测试失败 (退出码: {result.returncode})")
    
    return result.returncode


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="运行自动化测试")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    parser.add_argument("--coverage", "-c", action="store_true", help="生成覆盖率报告")
    parser.add_argument("--html", action="store_true", help="生成HTML报告")
    
    args = parser.parse_args()
    
    exit_code = run_tests(
        verbose=args.verbose,
        coverage=args.coverage,
        html_report=args.html
    )
    
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
