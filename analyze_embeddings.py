import torch
import matplotlib.pyplot as plt
import numpy as np

# --- 설정 ---
INPUT_FILE = "clap_embeddings_result_enhenced.pt"
GRAPH_FILENAME = "clap_analysis_histogram.png"
REPORT_FILENAME = "analysis_report.txt"

def main():
    print(f"Loading data from {INPUT_FILE}...")
    try:
        # map_location='cpu'를 사용하여 분석 시에는 GPU를 쓰지 않도록 함
        data = torch.load(INPUT_FILE, map_location='cpu')
    except FileNotFoundError:
        print(f"Error: '{INPUT_FILE}' 파일을 찾을 수 없습니다. 1단계(저장) 코드를 먼저 실행해주세요.")
        return

    audio_embeds = data["audio_embeds"]
    text_embeds = data["text_embeds"]
    texts = data["texts"]

    total_samples = len(texts)
    print(f"Loaded {total_samples} samples.")

    # 1. 코사인 유사도 계산
    # 이미 정규화(Normalize)된 상태로 저장했으므로 내적(Dot Product)만 하면 됨
    # (N, D) * (N, D) -> element-wise multiply -> sum(dim=1)
    print("Calculating cosine similarities...")
    similarities = (audio_embeds * text_embeds).sum(dim=1).numpy()

    # 2. 통계 계산
    avg_sim = np.mean(similarities)
    max_sim = np.max(similarities)
    min_sim = np.min(similarities)
    median_sim = np.median(similarities)

    print(f"Mean: {avg_sim:.4f}, Max: {max_sim:.4f}, Min: {min_sim:.4f}")

    # 3. 히스토그램 그리기 및 저장
    print(f"Generating histogram to {GRAPH_FILENAME}...")
    plt.figure(figsize=(12, 6))

    # 0~1 사이를 100개 구간으로 나눔
    bins = np.linspace(0, 1, 101)

    plt.hist(similarities, bins=bins, color='royalblue', edgecolor='black', alpha=0.7)
    plt.title(f'CLAP Similarity Distribution (N={total_samples})', fontsize=16)
    plt.xlabel('Cosine Similarity', fontsize=14)
    plt.ylabel('Count', fontsize=14)
    plt.xlim(0, 1) # X축 고정
    plt.grid(axis='y', alpha=0.3)

    plt.savefig(GRAPH_FILENAME)
    plt.close() # 메모리 해제
    print("Graph saved.")

    # 4. 상세 리포트 작성 (텍스트 파일 저장)
    print(f"Writing report to {REPORT_FILENAME}...")

    # 정렬 (인덱스 추출)
    sorted_indices = np.argsort(similarities)

    # 하위 20개 (유사도가 낮은, 정렬이 의심되는 데이터)
    worst_indices = sorted_indices[:20]
    # 상위 20개 (유사도가 높은, 매칭이 잘 된 데이터)
    best_indices = sorted_indices[-20:][::-1] # 역순으로 뒤집어서 1등부터 나오게

    with open(REPORT_FILENAME, "w", encoding="utf-8") as f:
        f.write("=== CLAP Embedding Analysis Report ===\n")
        f.write(f"Total Samples: {total_samples}\n")
        f.write(f"Mean Similarity: {avg_sim:.4f}\n")
        f.write(f"Median Similarity: {median_sim:.4f}\n")
        f.write(f"Max Similarity: {max_sim:.4f}\n")
        f.write(f"Min Similarity: {min_sim:.4f}\n")
        f.write("="*50 + "\n\n")

        f.write("=== BEST Matches (Top 20) ===\n")
        f.write("Score  | Text Prompt\n")
        f.write("-" * 50 + "\n")
        for idx in best_indices:
            score = similarities[idx]
            text = texts[idx]
            f.write(f"{score:.4f} | {text}\n")

        f.write("\n" + "="*50 + "\n\n")

        f.write("=== WORST Matches (Bottom 20) ===\n")
        f.write("Score  | Text Prompt\n")
        f.write("-" * 50 + "\n")
        for idx in worst_indices:
            score = similarities[idx]
            text = texts[idx]
            f.write(f"{score:.4f} | {text}\n")

    print("Analysis complete!")

if __name__ == "__main__":
    main()