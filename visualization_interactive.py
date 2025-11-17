"""
交互式可视化模块 - 使用 Plotly
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.decomposition import PCA

def visualize_clustering_interactive(all_means, cluster_labels, speaker_ids, 
                                     component_phonemes, cluster_df, save_path):
    """
    创建交互式 PCA 聚类图
    
    鼠标悬停显示：
    - Cluster ID
    - Speaker ID
    - Top Phoneme
    - Phoneme Purity
    - Cluster Type
    """
    # PCA 降维
    pca = PCA(n_components=2)
    means_2d = pca.fit_transform(all_means)
    
    # 准备数据框
    df = pd.DataFrame({
        'PC1': means_2d[:, 0],
        'PC2': means_2d[:, 1],
        'Cluster_ID': cluster_labels,
        'Speaker': speaker_ids,
        'Phoneme': component_phonemes
    })
    
    # 添加聚类统计信息
    cluster_info = {}
    for _, row in cluster_df.iterrows():
        cid = row['cluster_id']
        cluster_info[cid] = {
            'type': row['cluster_type'],
            'top_phoneme': row['top_phoneme'],
            'purity': row['phoneme_purity'],
            'n_speakers': row['n_unique_speakers']
        }
    
    df['Cluster_Type'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['type'])
    df['Top_Phoneme'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['top_phoneme'])
    df['Purity'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['purity'])
    df['N_Speakers'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['n_speakers'])
    
    # 创建交互式散点图
    fig = px.scatter(
        df, 
        x='PC1', 
        y='PC2',
        color='Cluster_ID',
        hover_data={
            'PC1': ':.2f',
            'PC2': ':.2f',
            'Cluster_ID': True,
            'Speaker': True,
            'Phoneme': True,
            'Cluster_Type': True,
            'Top_Phoneme': True,
            'Purity': ':.2%',
            'N_Speakers': True
        },
        title=f'GMM Means Clustering (PCA Projection)<br>PC1: {pca.explained_variance_ratio_[0]:.2%}, PC2: {pca.explained_variance_ratio_[1]:.2%}',
        labels={
            'PC1': f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)',
            'PC2': f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)'
        },
        color_continuous_scale='Viridis',
        opacity=0.7
    )
    
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(
        width=1400,
        height=1000,
        font=dict(size=12),
        hovermode='closest'
    )
    
    # 保存为 HTML（可在浏览器打开）
    fig.write_html(save_path)
    print(f"✅ Interactive PCA visualization saved: {save_path}")
    print(f"   Open in browser: file://{save_path}")

def visualize_clustering_interactive_advanced(all_means, cluster_labels, speaker_ids, 
                                              component_phonemes, cluster_df, save_path):
    """
    高级交互版本 - 可以选择显示特定聚类
    """
    pca = PCA(n_components=2)
    means_2d = pca.fit_transform(all_means)
    
    # 准备数据
    df = pd.DataFrame({
        'PC1': means_2d[:, 0],
        'PC2': means_2d[:, 1],
        'Cluster_ID': cluster_labels,
        'Speaker': speaker_ids,
        'Phoneme': component_phonemes
    })
    
    cluster_info = {}
    for _, row in cluster_df.iterrows():
        cid = row['cluster_id']
        cluster_info[cid] = {
            'type': row['cluster_type'],
            'top_phoneme': row['top_phoneme'],
            'purity': row['phoneme_purity'],
            'n_speakers': row['n_unique_speakers'],
            'n_components': row['n_components']
        }
    
    df['Cluster_Type'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['type'])
    df['Top_Phoneme'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['top_phoneme'])
    df['Purity'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['purity'])
    df['N_Speakers'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['n_speakers'])
    df['N_Components'] = df['Cluster_ID'].map(lambda x: cluster_info[x]['n_components'])
    
    # 创建图表
    fig = go.Figure()
    
    # 为每个聚类添加一个 trace（可以单独控制显示/隐藏）
    unique_clusters = sorted(df['Cluster_ID'].unique())
    
    for cluster_id in unique_clusters:
        cluster_data = df[df['Cluster_ID'] == cluster_id]
        ctype = cluster_info[cluster_id]['type']
        top_ph = cluster_info[cluster_id]['top_phoneme']
        
        # 自定义悬停文本
        hover_text = [
            f"<b>Cluster {cluster_id}</b><br>" +
            f"Type: {ctype}<br>" +
            f"Top Phoneme: {top_ph}<br>" +
            f"Purity: {cluster_info[cluster_id]['purity']:.1%}<br>" +
            f"Speakers: {cluster_info[cluster_id]['n_speakers']}<br>" +
            f"Components: {cluster_info[cluster_id]['n_components']}<br>" +
            f"---<br>" +
            f"This Component:<br>" +
            f"  Speaker: {row['Speaker']}<br>" +
            f"  Phoneme: {row['Phoneme']}<br>" +
            f"  PC1: {row['PC1']:.2f}<br>" +
            f"  PC2: {row['PC2']:.2f}"
            for _, row in cluster_data.iterrows()
        ]
        
        fig.add_trace(go.Scatter(
            x=cluster_data['PC1'],
            y=cluster_data['PC2'],
            mode='markers',
            name=f'C{cluster_id}: {top_ph} ({ctype})',
            marker=dict(size=6, opacity=0.7),
            text=hover_text,
            hoverinfo='text',
            visible=True  # 默认全部显示
        ))
    
    fig.update_layout(
        title=f'GMM Clustering - Interactive PCA Projection<br>PC1: {pca.explained_variance_ratio_[0]:.2%}, PC2: {pca.explained_variance_ratio_[1]:.2%}',
        xaxis_title=f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)',
        yaxis_title=f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)',
        width=1600,
        height=1000,
        hovermode='closest',
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.01,
            font=dict(size=9)
        )
    )
    
    fig.write_html(save_path)
    print(f"✅ Advanced interactive PCA saved: {save_path}")
    print(f"   Features:")
    print(f"   - Click legend to show/hide clusters")
    print(f"   - Hover for detailed info")
    print(f"   - Zoom/pan to explore")
