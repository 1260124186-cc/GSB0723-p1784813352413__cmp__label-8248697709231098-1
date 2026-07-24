"""
可视化服务测试
"""
import pytest
import base64

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.services.visualization_service import VisualizationService


class TestVisualizationService:
    """可视化服务测试"""
    
    @pytest.fixture
    def viz_service(self):
        """创建可视化服务实例"""
        return VisualizationService(output_dir="test_plots")
    
    def test_generate_fitness_curve_basic(self, viz_service):
        """测试基本适应度曲线生成"""
        fitness_history = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        
        result = viz_service.generate_fitness_curve(
            fitness_history=fitness_history,
            title="Test Fitness Curve"
        )
        
        # 应该返回非空的Base64字符串
        assert result is not None
        assert len(result) > 0
        
        # 验证是有效的Base64
        try:
            decoded = base64.b64decode(result)
            # PNG文件以特定字节开头
            assert decoded[:4] == b'\x89PNG'
        except Exception as e:
            pytest.fail(f"Invalid base64 image: {e}")
    
    def test_generate_fitness_curve_empty(self, viz_service):
        """测试空数据"""
        result = viz_service.generate_fitness_curve(
            fitness_history=[],
            title="Empty"
        )
        
        assert result == ""
    
    def test_generate_fitness_curve_with_target_line(self, viz_service):
        """测试包含目标线（200分）的曲线"""
        # 包含超过200的值
        fitness_history = list(range(50, 250, 10))
        
        result = viz_service.generate_fitness_curve(
            fitness_history=fitness_history,
            title="With Target Line"
        )
        
        assert result is not None
        assert len(result) > 0
    
    def test_generate_fitness_curve_moving_average(self, viz_service):
        """测试移动平均线"""
        fitness_history = list(range(100))
        
        result = viz_service.generate_fitness_curve(
            fitness_history=fitness_history,
            show_avg=True,
            window_size=10
        )
        
        assert result is not None
        assert len(result) > 0
    
    def test_generate_training_dashboard(self, viz_service):
        """测试训练仪表板生成"""
        result = viz_service.generate_training_dashboard(
            episode_rewards=list(range(100)),
            policy_losses=[0.1 * i for i in range(50)],
            value_losses=[0.2 * i for i in range(50)],
            temperatures=[1.0 * (0.99 ** i) for i in range(50)],
            task_id="test-task"
        )
        
        assert result is not None
        assert len(result) > 0
        
        # 验证是有效的Base64 PNG
        decoded = base64.b64decode(result)
        assert decoded[:4] == b'\x89PNG'
    
    def test_generate_genetic_progress(self, viz_service):
        """测试遗传算法进度图生成"""
        fitness_history = [50 + i * 2 for i in range(50)]
        
        result = viz_service.generate_genetic_progress(
            fitness_history=fitness_history,
            task_id="genetic-test"
        )
        
        assert result is not None
        assert len(result) > 0
    
    def test_generate_genetic_progress_with_avg(self, viz_service):
        """测试包含平均适应度的进度图"""
        fitness_history = [50 + i * 2 for i in range(50)]
        avg_fitness_history = [40 + i * 1.5 for i in range(50)]
        
        result = viz_service.generate_genetic_progress(
            fitness_history=fitness_history,
            avg_fitness_history=avg_fitness_history,
            task_id="genetic-test-avg"
        )
        
        assert result is not None
        assert len(result) > 0
    
    def test_generate_comparison_chart(self, viz_service):
        """测试网络对比图生成"""
        diff_rewards = [150 + i for i in range(20)]
        non_diff_rewards = [140 + i for i in range(20)]
        
        result = viz_service.generate_comparison_chart(
            diff_rewards=diff_rewards,
            non_diff_rewards=non_diff_rewards,
            title="Network Comparison"
        )
        
        assert result is not None
        assert len(result) > 0
    
    def test_moving_average_calculation(self, viz_service):
        """测试移动平均计算"""
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        window = 3
        
        result = viz_service._moving_average(data, window)
        
        # 结果长度应该是 len(data) - window + 1
        assert len(result) == len(data) - window + 1
        
        # 第一个值应该是 (1+2+3)/3 = 2
        assert result[0] == 2.0
        
        # 最后一个值应该是 (8+9+10)/3 = 9
        assert result[-1] == 9.0
    
    def test_moving_average_short_data(self, viz_service):
        """测试数据量小于窗口的移动平均"""
        data = [1, 2]
        window = 5
        
        result = viz_service._moving_average(data, window)
        
        # 数据量小于窗口，返回原数据
        assert result == data


class TestVisualizationIntegration:
    """可视化集成测试"""
    
    def test_full_training_visualization_flow(self):
        """测试完整的训练可视化流程"""
        viz_service = VisualizationService(output_dir="test_plots")
        
        # 模拟训练数据
        episode_rewards = [100 + i * 0.5 + (i % 10) for i in range(200)]
        policy_losses = [1.0 / (i + 1) for i in range(100)]
        value_losses = [2.0 / (i + 1) for i in range(100)]
        temperatures = [1.0 * (0.995 ** i) for i in range(100)]
        
        # 生成仪表板
        dashboard = viz_service.generate_training_dashboard(
            episode_rewards=episode_rewards,
            policy_losses=policy_losses,
            value_losses=value_losses,
            temperatures=temperatures,
            task_id="integration-test"
        )
        
        assert dashboard is not None
        
        # 生成单独的适应度曲线
        fitness_curve = viz_service.generate_fitness_curve(
            fitness_history=episode_rewards,
            title="Integration Test"
        )
        
        assert fitness_curve is not None
    
    def test_full_genetic_visualization_flow(self):
        """测试完整的遗传算法可视化流程"""
        viz_service = VisualizationService(output_dir="test_plots")
        
        # 模拟遗传算法数据
        fitness_history = [50 + i * 3 for i in range(100)]
        
        # 生成进度图
        progress = viz_service.generate_genetic_progress(
            fitness_history=fitness_history,
            task_id="genetic-integration"
        )
        
        assert progress is not None
        
        # 验证图片可解码
        decoded = base64.b64decode(progress)
        assert len(decoded) > 1000  # 图片应该有一定大小


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
