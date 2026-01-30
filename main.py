# ==========================================
# 0. 全局配置与样式设置
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import rankdata, dirichlet
import statsmodels.api as sm
import os
import warnings

# 抑制警告信息以获得更清晰的输出
warnings.filterwarnings('ignore')

# 设置学术标准的绘图样式
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False  # 确保负号正确显示

# 配置标志
USE_MOCK_DATA = True  # 如果目录中有实际的.csv文件，请设置为False
DATA_FILENAME = '2026_MCM_Problem_C_Data.csv'
OUTPUT_DIR = './dwts_analysis_output'

# 创建输出目录
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print(f"输出目录设置为: {OUTPUT_DIR}")


# ==========================================
# 1. 数据加载与模拟数据生成
# ==========================================

def generate_mock_data():
    """
    生成代表数据集，模拟MCM问题C数据的结构。
    重点关注第2季（Jerry Rice案例）和第27季（Bobby Bones案例）。
    """
    print("根据问题描述生成模拟数据...")

    data = []

    # --- 场景1: 第27季（Bobby Bones异常案例）---
    # 使用百分比系统，模拟决赛周
    # 选手: Bobby Bones（评委分低，观众票高），Milo（评委分高），Evanna（评委分高），Alexis（中）
    season = 27
    week = 10
    contestants_s27 = [
        {'name': 'Bobby Bones', 'industry': 'Radio', 'age': 38, 'judge_score': 24, 'result': '1st Place'},
        {'name': 'Milo Manheim', 'industry': 'Actor', 'age': 17, 'judge_score': 30, 'result': '2nd Place'},
        {'name': 'Evanna Lynch', 'industry': 'Actor', 'age': 27, 'judge_score': 30, 'result': '3rd Place'},
        {'name': 'Alexis Ren', 'industry': 'Model', 'age': 21, 'judge_score': 27, 'result': '4th Place'}
    ]
    for c in contestants_s27:
        row = {
            'celebrity_name': c['name'], 'season': season, 'week': week,
            'week_judge_total': c['judge_score'], 'results': c['result'],
            'celebrity_industry': c['industry'], 'celebrity_age_during_season': c['age'],
            'is_eliminated': 0  # 决赛，严格意义上没有淘汰，但排名很重要
        }
        data.append(row)

    # --- 场景2: 第2季（Jerry Rice效应）---
    # 使用排名系统。第4周淘汰
    season = 2
    week = 4
    # Jerry Rice尽管分数低但仍然存活。Lisa Rinna可能被淘汰（用于模型测试的假设）
    contestants_s2 = [
        {'name': 'Jerry Rice', 'industry': 'Athlete', 'age': 43, 'judge_score': 20, 'result': 'Safe'},
        {'name': 'Stacy Keibler', 'industry': 'Athlete', 'age': 26, 'judge_score': 29, 'result': 'Safe'},
        {'name': 'Drew Lachey', 'industry': 'Singer', 'age': 29, 'judge_score': 28, 'result': 'Safe'},
        {'name': 'Lisa Rinna', 'industry': 'Actor', 'age': 42, 'judge_score': 26, 'result': 'Eliminated'}
    ]
    for c in contestants_s2:
        row = {
            'celebrity_name': c['name'], 'season': season, 'week': week,
            'week_judge_total': c['judge_score'], 'results': c['result'],
            'celebrity_industry': c['industry'], 'celebrity_age_during_season': c['age'],
            'is_eliminated': 1 if c['result'] == 'Eliminated' else 0
        }
        data.append(row)

    # --- 场景3: 回归分析的随机数据 ---
    # 生成用于一般趋势的合成数据
    np.random.seed(42)
    industries = ['Athlete', 'Actor', 'Singer', 'Reality Star', 'Comedian']
    for i in range(50):
        ind = np.random.choice(industries)
        age = np.random.randint(20, 60)
        # 模拟: 运动员获得更好的评委分数，真人秀明星获得更好的观众投票（隐式）
        base_score = 22
        if ind == 'Athlete':
            base_score += 3
        if ind == 'Reality Star':
            base_score -= 2
        base_score -= (age - 30) * 0.1  # 轻微的年龄惩罚

        row = {
            'celebrity_name': f'Sim_Celeb_{i}',
            'season': np.random.randint(1, 34),
            'week': np.random.randint(1, 10),
            'week_judge_total': np.clip(base_score + np.random.normal(0, 2), 15, 30),
            'results': 'Safe',
            'celebrity_industry': ind,
            'celebrity_age_during_season': age,
            'is_eliminated': np.random.choice([0, 1], p=[0.8, 0.2])
        }
        data.append(row)

    return pd.DataFrame(data)


def load_data():
    """
    加载数据：如果USE_MOCK_DATA为True或实际数据文件不存在，则使用模拟数据
    """
    if USE_MOCK_DATA or not os.path.exists(DATA_FILENAME):
        if not USE_MOCK_DATA:
            print(f"警告: {DATA_FILENAME} 未找到。回退到模拟数据。")
        return generate_mock_data()
    else:
        print(f"从 {DATA_FILENAME} 加载实际数据...")
        # 注意：这需要CSV预先处理为具有'week_judge_total'等列
        # 由于原始CSV有单独的评委分数，真正的加载器会求和它们
        # 为了本脚本的简洁性，我们假设模拟数据结构
        df = pd.read_csv(DATA_FILENAME)
        # 如果提供原始文件，进行最小预处理以匹配模拟结构
        # (为简洁起见省略实现，假设为标准MCM格式)
        return df


# 加载数据
df = load_data()
print("数据加载成功。数据头部:")
print(df.head())


# ==========================================
# 2. 逆向优化：观众投票估计
# ==========================================

def simulate_fan_votes_monte_carlo(contestants_df, method='Rank', n_simulations=10000):
    """
    使用蒙特卡洛拒绝采样估计潜在观众投票。

    参数:
        contestants_df (pd.DataFrame): 特定一周的数据
        method (str): 'Rank' 或 'Percent'
        n_simulations (int): MC迭代次数

    返回:
        pd.DataFrame: 原始df，包含估计的观众投票份额（均值和标准差）
    """
    names = contestants_df['celebrity_name'].values
    judge_scores = contestants_df['week_judge_total'].values
    is_eliminated = contestants_df['is_eliminated'].values
    n = len(names)

    # 存储有效的投票分布
    valid_votes = []

    # 先验分布: 假设观众投票遵循狄利克雷分布（和为1）
    # 我们使用稍微集中的alpha来表示受欢迎程度的差异
    alpha = np.ones(n) * 1.0

    for _ in range(n_simulations):
        # 1. 采样观众投票份额
        vote_share = np.random.dirichlet(alpha)

        # 2. 基于方法计算总分
        if method == 'Rank':
            # 排名: 1是最好的（最高分数/票数）
            # Python的rankdata给最小值1，所以我们对(-score)进行排名
            j_rank = rankdata(-judge_scores, method='min')
            v_rank = rankdata(-vote_share, method='min')
            total_score = j_rank + v_rank
            # 淘汰: 排名和最高的被淘汰
            # 1是最高和（最差）
            elimination_rank = rankdata(-total_score, method='min')

        elif method == 'Percent':
            j_percent = judge_scores / np.sum(judge_scores)
            # 总百分比分数（通常50/50分割）
            total_score = (j_percent * 0.5) + (vote_share * 0.5)
            # 淘汰: 百分比最低的被淘汰
            # 1是最低分数（最差）
            elimination_rank = rankdata(total_score, method='min')

        # 3. 检查与实际结果的一致性
        # 识别实际被淘汰的人
        elim_indices = np.where(is_eliminated == 1)[0]

        consistent = True
        if len(elim_indices) > 0:
            # 在这个模拟中，实际被淘汰的人是否得到"最差"分数？
            # 对于排名方法: 最差 = 最高和（淘汰排名中的第1名）
            # 对于百分比方法: 最差 = 最低分数（淘汰排名中的第1名）
            # 上面的逻辑标准化了elimination_rank，所以1总是要回家的人

            for idx in elim_indices:
                if elimination_rank[idx] != 1:  # 为简单起见，假设单个淘汰
                    consistent = False
                    break

        # 如果没有人被淘汰（决赛），我们可以检查获胜者是否为#1
        # 对于S27 Bobby Bones（获胜者），他应该是最好的
        # 如果结果中有'1st Place'，添加获胜者检查
        winners = np.where(contestants_df['results'] == '1st Place')[0]
        if len(winners) > 0:
            # 最佳分数意味着在elimination_rank中最后（最高分数或最低排名和）
            # 简化：最佳分数检查
            if method == 'Percent':
                best_idx = np.argmax(total_score)
            else:  # Rank method
                best_idx = np.argmin(total_score)

            if best_idx != winners[0]:
                consistent = False

        if consistent:
            valid_votes.append(vote_share)

    if not valid_votes:
        print(f"警告: 对于方法 {method} 未找到一致的场景。增加搜索空间或放松约束。")
        return None

    # 4. 聚合结果
    valid_votes = np.array(valid_votes)
    est_mean = np.mean(valid_votes, axis=0)
    est_std = np.std(valid_votes, axis=0)

    contestants_df = contestants_df.copy()
    contestants_df['est_fan_share'] = est_mean
    contestants_df['est_fan_std'] = est_std

    return contestants_df


# --- 为第27季决赛运行估计（Bobby Bones案例）---
print("\n--- 分析第27季决赛（百分比方法） ---")
s27_data = df[(df['season'] == 27) & (df['week'] == 10)].copy()
s27_res = None
if not s27_data.empty:
    s27_res = simulate_fan_votes_monte_carlo(s27_data, method='Percent')
    if s27_res is not None:
        print(s27_res[['celebrity_name', 'week_judge_total', 'est_fan_share', 'est_fan_std']])
    else:
        print("无法估计第27季的观众投票")
else:
    print("未找到第27季数据")

# 可视化
if s27_res is not None and not s27_res.empty:
    plt.figure(figsize=(8, 5))
    plt.bar(s27_res['celebrity_name'], s27_res['est_fan_share'],
            yerr=s27_res['est_fan_std'], capsize=5, color='#4c72b0', alpha=0.8)
    plt.title('估计观众投票份额: 第27季决赛（Bobby Bones）', fontweight='bold')
    plt.ylabel('估计投票份额')
    plt.xlabel('名人')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/S27_Fan_Votes_Est.png", dpi=300)
    plt.show()


# ==========================================
# 3. 反事实分析：方法比较
# ==========================================

def compare_voting_methods(contestants_df, fan_vote_share):
    """
    模拟排名、百分比和评委拯救三种方法下的结果。
    """
    df_sim = contestants_df.copy()
    judge_scores = df_sim['week_judge_total'].values

    # 1. 百分比方法
    j_percent = judge_scores / np.sum(judge_scores)
    score_percent = (j_percent * 0.5) + (fan_vote_share * 0.5)
    df_sim['Percent_Score'] = score_percent

    # 2. 排名方法
    j_rank = rankdata(-judge_scores, method='min')  # 1是最好的
    v_rank = rankdata(-fan_vote_share, method='min')  # 1是最好的
    score_rank = j_rank + v_rank
    df_sim['Rank_Sum'] = score_rank

    # 3. 评委拯救（模拟）
    # 识别百分比方法中的后两名
    bottom_2_idx = np.argsort(score_percent)[:2]  # 最低分数
    # 评委拯救评委分数较高的那个
    if judge_scores[bottom_2_idx[0]] > judge_scores[bottom_2_idx[1]]:
        saved_idx = bottom_2_idx[0]
    else:
        saved_idx = bottom_2_idx[1]

    # 标记被拯救的人
    df_sim['Judge_Saved'] = 0
    if saved_idx < len(df_sim):
        df_sim.iloc[saved_idx, df_sim.columns.get_loc('Judge_Saved')] = 1

    return df_sim


if s27_res is not None and not s27_res.empty:
    print("\n--- 反事实分析: 如果第27季使用排名方法会怎样? ---")
    # 使用百分比模型估计的投票来看在排名模型中会发生什么
    cf_results = compare_voting_methods(s27_res, s27_res['est_fan_share'].values)
    print(cf_results[['celebrity_name', 'Percent_Score', 'Rank_Sum']])

    # 可视化比较
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('名人')
    ax1.set_ylabel('百分比方法分数（越高越好）', color=color)
    bars = ax1.bar(cf_results['celebrity_name'], cf_results['Percent_Score'],
                   color=color, alpha=0.6, label='百分比分数')
    ax1.tick_params(axis='y', labelcolor=color)
    plt.xticks(rotation=45)

    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('排名方法和（越低越好）', color=color)
    lines = ax2.plot(cf_results['celebrity_name'], cf_results['Rank_Sum'],
                     color=color, marker='o', linewidth=2, label='排名和')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.invert_yaxis()  # 反转因为排名1是最好的

    plt.title('投票机制比较: 第27季决赛')
    fig.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/S27_Method_Comparison.png", dpi=300)
    plt.show()


# ==========================================
# 4. 回归分析：属性影响
# ==========================================

def analyze_attributes(df):
    """
    对分数与属性进行回归分析。使用模拟数据进行演示。
    """
    print("\n--- 回归分析: 行业和年龄的影响 ---")

    # 编码分类变量
    df_reg = pd.get_dummies(df, columns=['celebrity_industry'], drop_first=True)

    # 将布尔值转换为整数
    bool_cols = df_reg.select_dtypes(include=['bool']).columns
    df_reg[bool_cols] = df_reg[bool_cols].astype(int)

    # 目标: 评委总分
    # 选择包含'celebrity_industry_'的列
    industry_cols = [c for c in df_reg.columns if 'celebrity_industry_' in c]
    X = df_reg[['celebrity_age_during_season'] + industry_cols]
    X = sm.add_constant(X)
    y = df_reg['week_judge_total']

    model = sm.OLS(y, X).fit()
    print(model.summary())

    # 绘制系数
    coefs = model.params.drop('const')
    errs = model.bse.drop('const')

    plt.figure(figsize=(10, 5))
    coefs.plot(kind='barh', xerr=errs, color='teal')
    plt.title('属性对评委分数的影响（回归系数）')
    plt.xlabel('系数值（对分数的影响）')
    plt.axvline(x=0, color='black', linewidth=0.8)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Attribute_Impact.png", dpi=300)
    plt.show()

    return model


# 运行属性分析
print("\n--- 开始属性分析 ---")
model = analyze_attributes(df)


# ==========================================
# 5. 提出的新系统：动态加权波达计数
# ==========================================

def dynamic_weighted_borda(contestants_df, fan_vote_share, week_num):
    """
    实现论文中描述的"动态加权波达计数"系统。
    权重随着周数进展从观众侧重转向评委侧重。
    """
    n = len(contestants_df)
    judge_scores = contestants_df['week_judge_total'].values

    # 1. 转换为波达点数（第1名得N分，第2名得N-1分...）
    # Rankdata给最小值1。我们想要最大值得最高分
    j_rank_asc = rankdata(judge_scores, method='average')  # 更高分数 = 更高排名值
    v_rank_asc = rankdata(fan_vote_share, method='average')

    # 2. 确定权重Lambda（时间依赖）
    # 早期周数（1-5）: 0.4评委，0.6观众
    # 中期周数（6-8）: 0.5评委，0.5观众
    # 后期周数（9+）: 0.6评委，0.4观众
    if week_num <= 5:
        lambda_t = 0.4
    elif week_num <= 8:
        lambda_t = 0.5
    else:
        lambda_t = 0.6

    # 3. 计算加权分数
    dwb_score = (lambda_t * j_rank_asc) + ((1 - lambda_t) * v_rank_asc)

    contestants_df = contestants_df.copy()
    contestants_df['DWB_Score'] = dwb_score
    contestants_df['DWB_Rank'] = rankdata(-dwb_score, method='min')  # 1是最好的

    return contestants_df, lambda_t


if s27_res is not None and not s27_res.empty:
    print("\n--- 新系统模拟: 第27季决赛 ---")
    s27_new, weight = dynamic_weighted_borda(s27_res, s27_res['est_fan_share'].values, 10)
    print(f"第10周权重 (Lambda): {weight}（倾向于评委）")
    print(s27_new[['celebrity_name', 'week_judge_total', 'est_fan_share', 'DWB_Score', 'DWB_Rank']])

    # 新系统与旧获胜者的可视化比较
    plt.figure(figsize=(8, 5))
    # 为每个名人创建独特的标记
    markers = ['o', 's', '^', 'D']
    for i, (idx, row) in enumerate(s27_new.iterrows()):
        plt.scatter(row['week_judge_total'], row['est_fan_share'],
                    s=200, c=[row['DWB_Rank']], cmap='viridis',
                    marker=markers[i % len(markers)], label=row['celebrity_name'])

    plt.title('提出的动态加权波达计数系统结果')
    plt.xlabel('评委分数')
    plt.ylabel('估计观众投票份额')
    plt.colorbar(label='DWB排名（越低越好）')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/New_System_Outcome.png", dpi=300)
    plt.show()

print("\n所有分析完成。结果和图像已保存到当前目录。")
