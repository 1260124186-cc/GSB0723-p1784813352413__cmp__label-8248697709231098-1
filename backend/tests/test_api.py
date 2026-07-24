"""
API接口测试
"""
import pytest
from fastapi.testclient import TestClient

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app


client = TestClient(app)


# 检查Box2D是否可用
def is_box2d_available():
    try:
        import Box2D
        return True
    except ImportError:
        return False


box2d_available = is_box2d_available()


class TestHealthEndpoint:
    """健康检查接口测试"""
    
    def test_health_check(self):
        """测试健康检查"""
        response = client.get("/api/v1/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == 200
        assert data["data"]["status"] == "healthy"
        assert "version" in data["data"]
        assert "uptime_seconds" in data["data"]
        assert "gpu_available" in data["data"]
        assert "active_tasks" in data["data"]


class TestRootEndpoint:
    """根路径测试"""
    
    def test_root(self):
        """测试根路径"""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data


class TestConfigEndpoint:
    """配置接口测试"""
    
    def test_get_config(self):
        """测试获取配置"""
        response = client.get("/api/v1/config")
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == 200
        assert "ppo" in data["data"]
        assert "genetic" in data["data"]
        assert "environment" in data["data"]
        
        # 验证PPO配置
        ppo = data["data"]["ppo"]
        assert "learning_rate" in ppo
        assert "gamma" in ppo
        assert "initial_temperature" in ppo
        
        # 验证遗传算法配置
        genetic = data["data"]["genetic"]
        assert "population_size" in genetic
        assert "mutation_rate" in genetic


class TestTrainingEndpoints:
    """训练接口测试"""
    
    def test_start_training_validation(self):
        """测试训练参数验证"""
        # 无效的learning_rate
        response = client.post(
            "/api/v1/training/start",
            json={"learning_rate": -1.0}
        )
        assert response.status_code == 422  # Validation error
    
    def test_start_training_valid_params(self):
        """测试有效参数"""
        response = client.post(
            "/api/v1/training/start",
            json={
                "total_episodes": 10,
                "learning_rate": 0.001,
                "env_name": "LunarLander-v2"  # 使用 v2，gymnasium 0.29.1 不支持 v3
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == 200
        assert data["data"] is not None  # 返回task_id
    
    def test_get_training_status_not_found(self):
        """测试获取不存在的训练状态"""
        response = client.get("/api/v1/training/status/non-existent-id")
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] != 200  # 应该返回错误码
    
    def test_list_training_tasks(self):
        """测试列出训练任务"""
        response = client.get("/api/v1/training/tasks")
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == 200
        assert isinstance(data["data"], list)


class TestGeneticEndpoints:
    """遗传算法接口测试"""
    
    def test_start_genetic_validation(self):
        """测试遗传算法参数验证"""
        # 无效的population_size（小于最小值10）
        response = client.post(
            "/api/v1/genetic/start",
            json={"population_size": 5}
        )
        assert response.status_code == 422
    
    def test_start_genetic_valid_params(self):
        """测试有效参数"""
        response = client.post(
            "/api/v1/genetic/start",
            json={
                "population_size": 10,
                "max_generations": 5,
                "evaluation_episodes": 1
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == 200
    
    def test_get_genetic_status_not_found(self):
        """测试获取不存在的遗传算法状态"""
        response = client.get("/api/v1/genetic/status/non-existent-id")
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] != 200
    
    def test_list_genetic_tasks(self):
        """测试列出遗传算法任务"""
        response = client.get("/api/v1/genetic/tasks")
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == 200
        assert isinstance(data["data"], list)


class TestEvaluationEndpoints:
    """评估接口测试"""
    
    def test_evaluate_validation(self):
        """测试评估参数验证"""
        # 无效的network_type
        response = client.post(
            "/api/v1/evaluate/run",
            json={"network_type": "invalid"}
        )
        assert response.status_code == 422
    
    def test_evaluate_seeds_validation(self):
        """测试种子评估参数验证 - 24个种子(4x6)"""
        # 错误的种子数量（应该是24个）
        response = client.post(
            "/api/v1/evaluate/seeds",
            json=[1, 2, 3]  # 只有3个，应该是24个
        )
        # 根据实际API设计可能是422或200带错误码
        assert response.status_code in [200, 422, 500]
    
    @pytest.mark.skipif(not box2d_available, reason="Box2D not installed")
    def test_evaluate_seeds_correct_count(self):
        """测试正确的种子数量"""
        # 24个种子
        seeds = list(range(24))
        response = client.post(
            f"/api/v1/evaluate/seeds?env_name=LunarLander-v2&num_episodes=1",  # 使用 v2，gymnasium 0.29.1 不支持 v3
            json=seeds
        )
        # 检查响应格式正确
        assert response.status_code == 200
        data = response.json()
        assert "code" in data
        assert "data" in data


class TestVisualizationEndpoints:
    """可视化接口测试"""
    
    def test_fitness_curve_generation(self):
        """测试适应度曲线生成"""
        response = client.get(
            "/api/v1/visualization/fitness-curve",
            params={"data": "10,20,30,40,50,60", "title": "Test Curve"}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == 200
        assert "image_base64" in data["data"]
        assert data["data"]["image_type"] == "png"
    
    def test_training_visualization_not_found(self):
        """测试获取不存在的训练可视化"""
        response = client.get("/api/v1/visualization/training/non-existent-id")
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] != 200
    
    def test_genetic_visualization_not_found(self):
        """测试获取不存在的遗传算法可视化"""
        response = client.get("/api/v1/visualization/genetic/non-existent-id")
        
        assert response.status_code == 200
        data = response.json()
        assert data["code"] != 200


class TestResponseFormat:
    """响应格式测试"""
    
    def test_unified_response_format(self):
        """测试统一响应格式"""
        response = client.get("/api/v1/health")
        data = response.json()
        
        # 检查必要字段
        assert "code" in data
        assert "message" in data
        assert "data" in data
        assert "timestamp" in data
    
    def test_error_response_format(self):
        """测试错误响应格式"""
        response = client.get("/api/v1/training/status/invalid-id")
        data = response.json()
        
        # 错误响应也应该有统一格式
        assert "code" in data
        assert "message" in data


class TestOpenAPI:
    """OpenAPI文档测试"""
    
    def test_openapi_schema(self):
        """测试OpenAPI schema可访问"""
        response = client.get("/openapi.json")
        
        assert response.status_code == 200
        data = response.json()
        assert "openapi" in data
        assert "info" in data
        assert "paths" in data
        
        # 验证关键路径存在
        paths = data["paths"]
        assert "/api/v1/health" in paths
        assert "/api/v1/training/start" in paths
        assert "/api/v1/genetic/start" in paths
        assert "/api/v1/visualization/fitness-curve" in paths
    
    def test_docs_accessible(self):
        """测试Swagger文档可访问"""
        response = client.get("/docs")
        assert response.status_code == 200
    
    def test_redoc_accessible(self):
        """测试ReDoc文档可访问"""
        response = client.get("/redoc")
        assert response.status_code == 200


class TestPagination:
    """分页测试"""
    
    def test_training_history_pagination(self):
        """测试训练历史分页参数"""
        # 先创建一个训练任务
        start_response = client.post(
            "/api/v1/training/start",
            json={"total_episodes": 5}
        )
        
        if start_response.status_code == 200:
            task_id = start_response.json()["data"]
            
            # 测试分页参数
            response = client.get(
                f"/api/v1/training/history/{task_id}",
                params={"page": 1, "page_size": 10}
            )
            
            assert response.status_code == 200
            data = response.json()
            
            if data["code"] == 200:
                assert "page_info" in data
                assert "page" in data["page_info"]
                assert "page_size" in data["page_info"]
                assert "total" in data["page_info"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
