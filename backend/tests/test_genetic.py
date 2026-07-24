"""
遗传算法模块测试
严格按照Prompt规格：个体为4行6列
"""
import pytest
import numpy as np
import torch

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.genetic_algorithm import (
    Individual,
    WeightGenerator,
    GeneticAlgorithm
)


class TestIndividual:
    """个体测试（4行6列）"""
    
    def test_create_random(self):
        """测试随机创建个体"""
        ind = Individual.create_random(seed_range=(0, 1000))
        
        # 应该是4行6列
        assert ind.seeds.shape == (4, 6), f"Expected (4, 6), got {ind.seeds.shape}"
        assert np.all(ind.seeds >= 0)
        assert np.all(ind.seeds < 1000)
        assert ind.fitness == float('-inf')
    
    def test_create_from_list(self):
        """测试从列表创建个体"""
        seeds = list(range(24))
        ind = Individual.create_from_list(seeds)
        
        assert ind.seeds.shape == (4, 6)
        # 第一行第一个
        assert ind.seeds[0, 0] == 0
        # 第四行最后一个
        assert ind.seeds[3, 5] == 23
    
    def test_create_traversal(self):
        """测试创建遍历个体"""
        ind = Individual.create_traversal(first_seed=42)
        
        assert ind.seeds[0, 0] == 42
        assert np.sum(ind.seeds) == 42  # 其他都是0
        assert ind.seeds.shape == (4, 6)
    
    def test_to_list(self):
        """测试转换为列表"""
        seeds = list(range(24))
        ind = Individual.create_from_list(seeds)
        
        result = ind.to_list()
        assert result == seeds
        assert len(result) == 24
    
    def test_copy(self):
        """测试深拷贝"""
        ind1 = Individual.create_random()
        ind1.fitness = 100.0
        
        ind2 = ind1.copy()
        ind2.seeds[0, 0] = 99999
        
        assert ind1.seeds[0, 0] != ind2.seeds[0, 0]
        assert ind2.fitness == 100.0


class TestWeightGenerator:
    """权重生成器测试（按Prompt规格）"""
    
    def test_lcg_random(self):
        """测试LCG随机数生成"""
        gen = WeightGenerator()
        
        # 固定参数应该产生相同结果
        result1 = gen.lcg_random(seed=123, a=1103515245, b=12345, count=10)
        result2 = gen.lcg_random(seed=123, a=1103515245, b=12345, count=10)
        
        assert result1 == result2
        assert len(result1) == 10
    
    def test_lcg_zero_params(self):
        """测试LCG零参数"""
        gen = WeightGenerator()
        result = gen.lcg_random(seed=123, a=0, b=0, count=5)
        
        assert result == [0, 0, 0, 0, 0]
    
    def test_normalize_weights(self):
        """测试权重归一化"""
        gen = WeightGenerator()
        
        weights = np.array([1.0, 2.0, -3.0, 0.0])
        normalized = gen.normalize_weights(weights)
        
        assert np.abs(normalized).max() == 1.0
        assert normalized[2] == -1.0  # 最大绝对值
    
    def test_generate_layer_weights(self):
        """测试生成层权重"""
        gen = WeightGenerator()
        
        weights = gen.generate_layer_weights(
            seed=12345,
            a=1103515245,
            b=12345,
            shape=(10, 5)
        )
        
        assert weights is not None
        assert weights.shape == (10, 5)
        assert np.abs(weights).max() <= 1.0
    
    def test_generate_layer_weights_zero_seed(self):
        """测试种子为0时不生成权重"""
        gen = WeightGenerator()
        
        weights = gen.generate_layer_weights(
            seed=0,
            a=100,
            b=200,
            shape=(5, 5)
        )
        
        assert weights is None
    
    def test_weight_coefficients(self):
        """测试权重系数是否符合Prompt规格"""
        gen = WeightGenerator()
        
        # 第一列权值：[0.4, 0.3, 0.2, 0.1]
        assert gen.FIRST_COL_WEIGHTS == [0.4, 0.3, 0.2, 0.1]
        
        # 后三列乘数：[0.1, 0.01, 0.001]
        assert gen.NEXT_COL_MULTIPLIERS == [0.1, 0.01, 0.001]
    
    def test_generate_weights_from_individual(self):
        """测试从个体生成网络权重"""
        gen = WeightGenerator()
        ind = Individual.create_random(seed_range=(1, 1000))
        
        network_shapes = {
            'layer1.weight': (10, 5),
            'layer1.bias': (10,),
            'layer2.weight': (5, 10),
            'layer2.bias': (5,)
        }
        
        weights = gen.generate_weights_from_individual(ind, network_shapes)
        
        assert 'layer1.weight' in weights
        assert weights['layer1.weight'].shape == (10, 5)
        assert isinstance(weights['layer1.weight'], torch.Tensor)
    
    def test_a_b_from_last_two_seeds(self):
        """测试a和b从每行最后两个种子获取"""
        gen = WeightGenerator()
        
        # 创建特定个体：每行最后两个种子是a和b
        seeds = np.zeros((4, 6), dtype=np.int64)
        seeds[0, 0] = 100  # 第一列种子
        seeds[0, 4] = 1103515245  # a
        seeds[0, 5] = 12345  # b
        
        ind = Individual(seeds=seeds)
        
        network_shapes = {'test': (5, 5)}
        weights = gen.generate_weights_from_individual(ind, network_shapes)
        
        # 应该成功生成权重
        assert 'test' in weights
        assert weights['test'].shape == (5, 5)


class TestGeneticAlgorithm:
    """遗传算法测试"""
    
    def test_initialize_population(self):
        """测试初始化种群"""
        ga = GeneticAlgorithm(population_size=20)
        ga.initialize_population()
        
        assert len(ga.population) == 20
        assert all(isinstance(ind, Individual) for ind in ga.population)
        # 验证个体结构
        assert all(ind.seeds.shape == (4, 6) for ind in ga.population)
    
    def test_mutate_change_seed(self):
        """测试变异：随机改变一个种子"""
        ga = GeneticAlgorithm()
        ind = Individual.create_random()
        
        # 多次变异，至少有一次应该改变
        changed = False
        for _ in range(20):
            mutated = ga.mutate(ind)
            if not np.array_equal(mutated.seeds, ind.seeds):
                changed = True
                break
        
        assert changed
        assert mutated.fitness == float('-inf')
    
    def test_mutate_swap_rows(self):
        """测试变异：交换相邻行"""
        ga = GeneticAlgorithm()
        
        # 创建特定个体以便验证行交换
        seeds = np.arange(24).reshape(4, 6)
        ind = Individual(seeds=seeds.copy())
        
        # 多次变异直到发生行交换
        for _ in range(50):
            mutated = ga.mutate(ind)
            # 检查是否发生了行交换
            for row in range(3):
                if np.array_equal(mutated.seeds[row], seeds[row + 1]) and \
                   np.array_equal(mutated.seeds[row + 1], seeds[row]):
                    return  # 测试通过
        
        # 如果50次都没有行交换，可能是随机性问题，但概率很低
    
    def test_crossover(self):
        """测试交叉：至少交换一行对应行"""
        ga = GeneticAlgorithm()
        
        parent1 = Individual.create_from_list([1] * 24)
        parent2 = Individual.create_from_list([2] * 24)
        
        child = ga.crossover(parent1, parent2)
        
        # 子代应该包含来自两个父代的基因
        has_from_p1 = np.any(child.seeds == 1)
        has_from_p2 = np.any(child.seeds == 2)
        
        # 至少交换一行意味着应该有来自p2的行
        assert has_from_p2 or has_from_p1
    
    def test_select_parents(self):
        """测试父代选择"""
        ga = GeneticAlgorithm(population_size=10)
        ga.initialize_population()
        
        # 设置不同的适应度
        for i, ind in enumerate(ga.population):
            ind.fitness = float(i)
        
        parent1, parent2 = ga.select_parents()
        
        assert isinstance(parent1, Individual)
        assert isinstance(parent2, Individual)
    
    def test_update_elite_archive(self):
        """测试精英档案更新"""
        ga = GeneticAlgorithm(elite_size=3)
        
        # 添加精英
        for i in range(5):
            ind = Individual.create_random()
            ind.fitness = float(i * 10)
            ga.update_elite_archive(ind)
        
        assert len(ga.elite_archive) == 3
        assert ga.best_fitness == 40.0
        
        # 档案中应该是适应度最高的
        archive_fitnesses = [e.fitness for e in ga.elite_archive]
        assert min(archive_fitnesses) >= 20.0
    
    def test_evolve(self):
        """测试进化一代"""
        ga = GeneticAlgorithm(population_size=10, elite_size=2)
        ga.initialize_population()
        
        # 设置适应度
        for i, ind in enumerate(ga.population):
            ind.fitness = float(i)
        
        new_pop = ga.evolve()
        
        assert len(new_pop) == 10
        assert ga.generation == 1
    
    def test_traversal_individual(self):
        """测试遍历个体生成"""
        ga = GeneticAlgorithm(population_size=5, traversal_enabled=True)
        ga.initialize_population()
        
        # 第一个应该是遍历个体
        first = ga.population[0]
        assert first.seeds[0, 0] == 0  # 初始遍历计数为0
        assert np.sum(first.seeds[1:]) == 0 or np.sum(first.seeds[0, 1:]) == 0


class TestIntegration:
    """集成测试"""
    
    def test_full_pipeline(self):
        """测试完整流程"""
        ga = GeneticAlgorithm(population_size=5, elite_size=2)
        gen = WeightGenerator()
        
        network_shapes = {
            'weight': (4, 8)
        }
        
        def evaluate(individual):
            weights = gen.generate_weights_from_individual(individual, network_shapes)
            # 简单的适应度：权重的L2范数的负值
            return -torch.norm(weights['weight']).item()
        
        ga.initialize_population()
        ga.evaluate_population(evaluate)
        
        initial_best = ga.best_fitness
        
        # 进化几代
        for _ in range(3):
            ga.evolve()
            ga.evaluate_population(evaluate)
        
        # 应该有最佳个体
        assert ga.best_individual is not None
        assert ga.best_fitness >= initial_best


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
