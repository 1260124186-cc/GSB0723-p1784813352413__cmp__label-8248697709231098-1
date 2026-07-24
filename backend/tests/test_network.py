"""
神经网络模块测试
"""
import pytest
import torch
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.network import (
    NonDifferentiableAttentionLayer,
    DifferentiableAttentionLayer,
    NonDifferentiableNetwork,
    DifferentiableNetwork
)


class TestNonDifferentiableAttentionLayer:
    """不可微注意力选择层测试"""
    
    def test_forward_single(self):
        """测试单样本前向传播"""
        layer = NonDifferentiableAttentionLayer(input_dim=8, output_dim=24)
        
        x = torch.randn(8)
        output = layer(x)
        
        # 输出应该是 input_dim * 3 = 24
        assert output.shape == (24,), f"Expected shape (24,), got {output.shape}"
    
    def test_forward_batch(self):
        """测试批量前向传播"""
        layer = NonDifferentiableAttentionLayer(input_dim=8, output_dim=24)
        
        x = torch.randn(4, 8)
        output = layer(x)
        
        assert output.shape == (4, 24), f"Expected shape (4, 24), got {output.shape}"
    
    def test_deterministic(self):
        """测试确定性输出"""
        layer = NonDifferentiableAttentionLayer(input_dim=8, output_dim=24)
        layer.eval()
        
        x = torch.randn(8)
        with torch.no_grad():
            output1 = layer(x)
            output2 = layer(x)
        
        assert torch.allclose(output1, output2)


class TestDifferentiableAttentionLayer:
    """可微注意力选择层测试"""
    
    def test_forward(self):
        """测试前向传播"""
        layer = DifferentiableAttentionLayer(input_dim=8, output_dim=24, temperature=1.0)
        
        x = torch.randn(8)
        output = layer(x)
        
        assert output.shape == (24,)
    
    def test_gradient_flow(self):
        """测试梯度流动"""
        layer = DifferentiableAttentionLayer(input_dim=8, output_dim=24, temperature=1.0)
        
        x = torch.randn(8, requires_grad=True)
        output = layer(x)
        loss = output.sum()
        loss.backward()
        
        assert x.grad is not None
        assert not torch.all(x.grad == 0)
    
    def test_temperature_setting(self):
        """测试温度设置"""
        layer = DifferentiableAttentionLayer(input_dim=8, output_dim=24, temperature=1.0)
        
        assert layer.temperature == 1.0
        layer.set_temperature(0.5)
        assert layer.temperature == 0.5
        layer.set_temperature(0.0)  # 应该被限制为最小值
        assert layer.temperature > 0


class TestNonDifferentiableNetwork:
    """不可微网络测试"""
    
    def test_forward_single(self):
        """测试单样本前向传播"""
        network = NonDifferentiableNetwork(state_dim=8, action_dim=4)
        
        state = torch.randn(8)
        output = network(state)
        
        assert output.shape == (4,), f"Expected shape (4,), got {output.shape}"
    
    def test_forward_batch(self):
        """测试批量前向传播"""
        network = NonDifferentiableNetwork(state_dim=8, action_dim=4)
        
        states = torch.randn(16, 8)
        outputs = network(states)
        
        assert outputs.shape == (16, 4), f"Expected shape (16, 4), got {outputs.shape}"
    
    def test_deterministic(self):
        """测试确定性输出"""
        network = NonDifferentiableNetwork(state_dim=8, action_dim=4)
        network.eval()
        
        state = torch.randn(8)
        with torch.no_grad():
            output1 = network(state)
            output2 = network(state)
        
        assert torch.allclose(output1, output2)
    
    def test_different_state_dims(self):
        """测试不同状态维度"""
        for state_dim in [4, 8, 16]:
            network = NonDifferentiableNetwork(state_dim=state_dim, action_dim=4)
            state = torch.randn(state_dim)
            output = network(state)
            assert output.shape == (4,)


class TestDifferentiableNetwork:
    """可微网络测试"""
    
    def test_forward(self):
        """测试前向传播"""
        network = DifferentiableNetwork(state_dim=8, action_dim=4, initial_temperature=1.0)
        
        state = torch.randn(8)
        output = network(state)
        
        assert output.shape == (4,)
    
    def test_gradient_flow(self):
        """测试梯度流动"""
        network = DifferentiableNetwork(state_dim=8, action_dim=4)
        
        state = torch.randn(8, requires_grad=True)
        output = network(state)
        loss = output.sum()
        loss.backward()
        
        assert state.grad is not None
        assert not torch.all(state.grad == 0)
    
    def test_temperature_annealing(self):
        """测试温度退火"""
        network = DifferentiableNetwork(state_dim=8, action_dim=4, initial_temperature=1.0)
        
        assert network.temperature == 1.0
        
        # 退火
        new_temp = network.anneal_temperature(decay_rate=0.9, min_temperature=0.1)
        assert new_temp == 0.9
        assert network.temperature == 0.9
        
        # 多次退火直到最小值
        for _ in range(100):
            network.anneal_temperature(decay_rate=0.9, min_temperature=0.1)
        
        assert network.temperature == 0.1
    
    def test_copy_weights(self):
        """测试权重复制"""
        network1 = DifferentiableNetwork(state_dim=8, action_dim=4)
        network2 = DifferentiableNetwork(state_dim=8, action_dim=4)
        
        # 权重应该不同
        state = torch.randn(8)
        with torch.no_grad():
            out1_before = network1(state)
            out2_before = network2(state)
        
        # 复制权重
        network2.copy_weights_from(network1)
        
        with torch.no_grad():
            out1_after = network1(state)
            out2_after = network2(state)
        
        assert torch.allclose(out1_after, out2_after)


class TestRegularization:
    """正则化测试"""
    
    def test_regularization_loss(self):
        """测试正则化损失计算"""
        diff_net = DifferentiableNetwork(state_dim=8, action_dim=4)
        target_net = NonDifferentiableNetwork(state_dim=8, action_dim=4)
        
        # 初始时权重不同，损失应该大于0
        reg_loss = diff_net.get_regularization_loss(target_net)
        assert reg_loss.item() > 0
        
        # 复制权重后，损失应该为0
        diff_net.copy_weights_from(target_net)
        reg_loss = diff_net.get_regularization_loss(target_net)
        assert reg_loss.item() < 1e-6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
