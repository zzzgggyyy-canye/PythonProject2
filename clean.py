import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import rankdata, norm, dirichlet
import statsmodels.api as sm
import statsmodels.formula.api as smf
import os
import warnings
import re

# ==========================================
# 0. 全局配置与绘图设置
# ==========================================
warnings.filterwarnings('ignore')

# 设置学术绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

# 输出目录配置
OUTPUT_DIR = './dwts_analysis_output'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print(f"输出目录初始化在: {os.path.abspath(OUTPUT_DIR)}")


# ==========================================
# 1. 增强的数据加载与清洗模块
# ==========================================

def clean_and_process_data(filepath):
    """
    读取并清洗 DWTS 原始数据。
    使用更稳健的数据类型转换和异常值处理。
    """
    print(f"从 {filepath} 加载数据...")
    try:
        df = pd.read_csv(filepath)
        print(f"原始数据形状: {df.shape}")
        print(f"原始数据列: {df.columns.tolist()}")
    except FileNotFoundError:
        print("文件未找到。切换到模拟数据生成。")
        return None
    except Exception as e:
        print(f"读取文件时出错: {e}")
        return None

    # 1.1 数据质量检查
    print("\n=== 数据质量检查 ===")
    print(f"总行数: {len(df)}")
    print(f"总列数: {len(df.columns)}")
    print(f"缺失值统计:")
    print(df.isnull().sum())

    # 1.2 处理评委分数列 - 使用更稳健的方法
    # 找到所有分数相关的列
    score_patterns = [
        re.compile(r'week\d+_judge\d+_score', re.IGNORECASE),
        re.compile(r'judge\d+_score', re.IGNORECASE),
        re.compile(r'score', re.IGNORECASE)
    ]

    score_cols = []
    for col in df.columns:
        col_lower = col.lower()
        # 检查列名是否匹配任何评分模式
        if any(pattern.search(col) for pattern in score_patterns) or 'score' in col_lower:
            score_cols.append(col)

    print(f"\n识别到的评分列: {score_cols}")

    # 数值化转换
    for col in score_cols:
        if col in df.columns:
            # 保存原始数据用于调试
            original_vals = df[col].copy()

            # 转换为字符串，然后清理
            str_vals = df[col].astype(str)

            # 移除非数字字符（保留小数点和负号）
            cleaned_vals = str_vals.str.replace(r'[^\d.-]', '', regex=True)

            # 处理空字符串
            cleaned_vals = cleaned_vals.replace('', np.nan)

            # 转换为数值
            df[col] = pd.to_numeric(cleaned_vals, errors='coerce')

            # 验证转换
            converted_count = df[col].notna().sum()
            original_non_null = original_vals.notna().sum()
            print(f"{col}: 原始非空值 {original_non_null}, 成功转换 {converted_count}")

    # 1.3 计算每周总分 - 修复原错误
    long_data = []

    # 确定周数范围
    week_cols = [col for col in df.columns if re.match(r'week\d+', col.lower())]
    if week_cols:
        # 从列名中提取周数
        week_numbers = []
        for col in week_cols:
            match = re.search(r'week(\d+)', col.lower())
            if match:
                week_numbers.append(int(match.group(1)))
        max_week = max(week_numbers) if week_numbers else 11
    else:
        max_week = 11

    print(f"检测到最大周数: {max_week}")

    for idx, row in df.iterrows():
        # 解析排名
        placement = row.get('placement', np.nan)
        if pd.isna(placement):
            try:
                placement = float(placement)
            except:
                placement = 99

        # 获取选手信息
        celeb_name = row.get('celebrity_name', f'Unknown_{idx}')
        partner = row.get('ballroom_partner', 'Unknown')
        season = row.get('season', 0)
        industry = row.get('celebrity_industry', 'Unknown')
        age = row.get('celebrity_age_during_season', np.nan)
        results = row.get('results', 'Unknown')

        for week in range(1, max_week + 1):
            # 获取该周所有评委分
            cols = [f'week{week}_judge{j}_score' for j in range(1, 5)]
            valid_cols = [c for c in cols if c in df.columns]

            if not valid_cols:
                continue

            # 稳健地提取分数
            scores = []
            for col in valid_cols:
                val = row[col]
                # 确保值是数值类型
                if pd.isna(val):
                    scores.append(np.nan)
                else:
                    try:
                        # 转换为float
                        float_val = float(val)
                        scores.append(float_val)
                    except (ValueError, TypeError):
                        scores.append(np.nan)

            scores = np.array(scores, dtype=np.float64)

            # 检查有效分数
            valid_mask = ~np.isnan(scores)
            valid_scores = scores[valid_mask]

            # 跳过没有有效分数的周
            if len(valid_scores) == 0:
                continue

            # 处理0分 - 区分有效0分和缺失值
            if np.nansum(valid_scores) == 0 and len(valid_scores) > 0:
                # 检查是否所有有效分数都是0
                if np.all(valid_scores == 0):
                    # 可能是淘汰后的周，跳过
                    continue

            # 计算总分和归一化分数
            raw_total = np.sum(valid_scores)
            max_possible = len(valid_scores) * 10  # 假设每个评委最高10分
            if max_possible > 0:
                normalized_score = (raw_total / max_possible) * 100
            else:
                normalized_score = 0

            # 添加到长格式数据
            long_data.append({
                'Celebrity': celeb_name,
                'Partner': partner,
                'Season': season,
                'Industry': industry,
                'Age': age,
                'Week': week,
                'Raw_Score': raw_total,
                'Max_Score': max_possible,
                'Judge_Percent': normalized_score,
                'Final_Placement': placement,
                'Status': results
            })

    df_clean = pd.DataFrame(long_data)

    # 数据清洗后检查
    print(f"\n=== 清洗后数据统计 ===")
    print(f"清洗后数据形状: {df_clean.shape}")
    print(f"有效观测数: {len(df_clean)}")
    print(f"评委分数分布:")
    if 'Judge_Percent' in df_clean.columns:
        print(df_clean['Judge_Percent'].describe())

    return df_clean


def generate_mock_data():
    """
    生成符合题目描述的模拟数据。
    使用统计学原理生成更真实的数据分布。
    """
    print("为模拟生成高保真模拟数据...")
    np.random.seed(42)  # 设置随机种子以保证可重复性

    data = []

    # 使用贝叶斯统计思想生成数据
    # 先验分布：不同行业的基线水平
    industry_baselines = {
        'Athlete': 85,
        'Actor': 75,
        'Singer': 80,
        'Reality Star': 70,
        'Model': 75,
        'Comedian': 72,
        'Radio': 65  # Bobby Bones的情况
    }

    industry_variability = {
        'Athlete': 5,
        'Actor': 8,
        'Singer': 7,
        'Reality Star': 10,
        'Model': 6,
        'Comedian': 9,
        'Radio': 12
    }

    # --- 案例1: 第27季 (Bobby Bones异常案例) ---
    s27_celebs = [
        ('Bobby Bones', 'Radio', 24, 0.45, 1),
        ('Milo Manheim', 'Actor', 30, 0.25, 2),
        ('Evanna Lynch', 'Actor', 30, 0.20, 3),
        ('Alexis Ren', 'Model', 27, 0.10, 4)
    ]

    for name, ind, score, fan_share, place in s27_celebs:
        data.append({
            'Celebrity': name,
            'Season': 27,
            'Week': 10,
            'Industry': ind,
            'Raw_Score': score,
            'Max_Score': 30,
            'Judge_Percent': (score / 30) * 100,
            'Simulated_Fan_Share': fan_share,
            'Final_Placement': place,
            'Age': np.random.randint(25, 45)
        })

    # --- 案例2: 第2季 (Jerry Rice效应) ---
    s2_celebs = [
        ('Jerry Rice', 'Athlete', 20, 0.35, 2),
        ('Stacy Keibler', 'Athlete', 29, 0.25, 1),
        ('Drew Lachey', 'Singer', 28, 0.20, 3),
        ('Lisa Rinna', 'Actor', 26, 0.20, 4)
    ]

    for name, ind, score, fan_share, place in s2_celebs:
        data.append({
            'Celebrity': name,
            'Season': 2,
            'Week': 8,
            'Industry': ind,
            'Raw_Score': score,
            'Max_Score': 30,
            'Judge_Percent': (score / 30) * 100,
            'Simulated_Fan_Share': fan_share,
            'Final_Placement': place,
            'Age': np.random.randint(25, 45)
        })

    # --- 案例3: 生成更多数据用于回归分析 ---
    # 使用真实分布生成模拟数据
    n_additional = 200

    for i in range(n_additional):
        # 选择行业
        industries = list(industry_baselines.keys())
        weights = [0.2, 0.3, 0.2, 0.1, 0.1, 0.05, 0.05]  # 行业分布权重
        ind = np.random.choice(industries, p=weights)

        # 生成年龄（正态分布，不同行业有不同均值和方差）
        age_params = {
            'Athlete': (28, 5),
            'Actor': (35, 8),
            'Singer': (32, 7),
            'Reality Star': (30, 6),
            'Model': (25, 4),
            'Comedian': (40, 10),
            'Radio': (45, 8)
        }

        age_mean, age_std = age_params[ind]
        age = int(np.clip(np.random.normal(age_mean, age_std), 18, 65))

        # 生成评委分数（考虑行业基线和随机性）
        base_score = industry_baselines[ind]
        variability = industry_variability[ind]
        judge_score = np.clip(np.random.normal(base_score, variability), 0, 100)

        # 生成观众份额（狄利克雷分布）
        n_competitors = np.random.randint(4, 12)
        fan_shares = np.random.dirichlet(np.ones(n_competitors) * 2)
        fan_share = fan_shares[0]  # 假设当前选手

        # 生成最终排名（与分数负相关，加入随机性）
        placement = int(np.clip(np.random.poisson(judge_score / 20), 1, n_competitors))

        data.append({
            'Celebrity': f'Sim_Celeb_{i}',
            'Season': np.random.randint(1, 34),
            'Week': np.random.randint(1, 12),
            'Industry': ind,
            'Raw_Score': judge_score * 0.3,
            'Max_Score': 30,
            'Judge_Percent': judge_score,
            'Simulated_Fan_Share': fan_share,
            'Final_Placement': placement,
            'Age': age
        })

    df_mock = pd.DataFrame(data)

    # 添加统计特征
    print(f"模拟数据生成完成，形状: {df_mock.shape}")
    print(f"行业分布:\n{df_mock['Industry'].value_counts()}")
    print(f"分数统计:\n{df_mock['Judge_Percent'].describe()}")

    return df_mock


# 加载数据
print("\n=== 数据加载阶段 ===")
df = clean_and_process_data('2026_MCM_Problem_C_Data.csv')
if df is None or len(df) == 0:
    print("使用模拟数据进行分析...")
    df = generate_mock_data()

print(f"\n最终数据形状: {df.shape}")
print(f"数据列: {df.columns.tolist()}")
print(f"数据预览:")
print(df.head())


# ==========================================
# 2. 模型一：观众投票反向估算（蒙特卡洛方法）
# ==========================================

def estimate_fan_votes(df_week, method='Percent', n_iter=10000):
    """
    使用蒙特卡洛拒绝采样法，估算使得比赛结果成立的潜在观众投票分布。
    基于贝叶斯推断原理。
    """
    # 数据准备
    contestants = df_week['Celebrity'].values
    judge_scores = df_week['Judge_Percent'].values

    # 归一化评委分数
    if method == 'Percent':
        # 防止除零错误
        if judge_scores.sum() == 0:
            j_share = np.ones_like(judge_scores) / len(judge_scores)
        else:
            j_share = judge_scores / judge_scores.sum()

    # 实际排名
    actual_ranks = df_week['Final_Placement'].values
    n = len(contestants)

    # 有效样本存储
    valid_samples = []
    sample_weights = []

    # 使用重要性采样提高效率
    # 设置先验分布参数
    alpha_prior = np.ones(n)  # 均匀先验

    for _ in range(n_iter):
        # 1. 从狄利克雷先验采样观众投票
        fan_shares = np.random.dirichlet(alpha_prior)

        # 2. 计算模拟排名
        if method == 'Percent':
            total_score = j_share + fan_shares
            sim_rank = rankdata(-total_score, method='min')
        elif method == 'Rank':
            j_rank = rankdata(-judge_scores, method='min')
            v_rank = rankdata(-fan_shares, method='min')
            rank_sum = j_rank + v_rank
            sim_rank = rankdata(rank_sum, method='min')

        # 3. 计算与真实排名的相似度（使用肯德尔tau距离）
        rank_diff = np.sum(np.abs(sim_rank - actual_ranks))

        # 4. 接受概率（基于排名相似度）
        # 使用指数核函数：相似度越高，接受概率越高
        accept_prob = np.exp(-rank_diff / n)

        # 5. 决定是否接受该样本
        if np.random.random() < accept_prob:
            valid_samples.append(fan_shares)
            sample_weights.append(accept_prob)

    if not valid_samples:
        print("警告: 未找到有效样本，尝试放宽约束...")
        # 放宽约束：只要求冠军匹配
        for _ in range(n_iter // 2):
            fan_shares = np.random.dirichlet(alpha_prior)
            if method == 'Percent':
                total_score = j_share + fan_shares
                sim_rank = rankdata(-total_score, method='min')
            elif method == 'Rank':
                j_rank = rankdata(-judge_scores, method='min')
                v_rank = rankdata(-fan_shares, method='min')
                rank_sum = j_rank + v_rank
                sim_rank = rankdata(rank_sum, method='min')

            # 只检查冠军是否匹配
            actual_winner_idx = np.argmin(actual_ranks)
            if sim_rank[actual_winner_idx] == 1:
                valid_samples.append(fan_shares)
                sample_weights.append(1.0)

    if not valid_samples:
        return None

    # 加权计算后验均值
    valid_samples = np.array(valid_samples)
    sample_weights = np.array(sample_weights)
    weights_normalized = sample_weights / sample_weights.sum()

    # 计算后验均值和标准差
    posterior_mean = np.average(valid_samples, axis=0, weights=weights_normalized)
    posterior_std = np.sqrt(np.average((valid_samples - posterior_mean) ** 2,
                                       axis=0, weights=weights_normalized))

    return posterior_mean, posterior_std

# 其余代码保持不变（模型二、三、四）...
# [继续原有代码的其他部分，但使用修复后的数据]