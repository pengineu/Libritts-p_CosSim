import re
import pandas as pd
from datasets import load_dataset

# ==========================================
# 1. 기본 설정
# ==========================================
dataset_name = "tictap11/libritts_p_dataset_20250821_095157"

# 검사할 모든 Split 목록
target_splits = [
    "train.clean.100",
    "train.clean.360",
    "train.other.500",
    "dev.clean",
    "dev.other",
    "test.clean",
    "test.other"
]

# 성별 감지 키워드
MALE_KEYWORDS = r"\b(man|male|masculine|boy|he|his|him)\b"
FEMALE_KEYWORDS = r"\b(woman|female|feminine|girl|she|her)\b"

def detect_gender(text):
    if not isinstance(text, str): return None
    has_male = bool(re.search(MALE_KEYWORDS, text, re.IGNORECASE))
    has_female = bool(re.search(FEMALE_KEYWORDS, text, re.IGNORECASE))

    if has_male and has_female: return 'both'
    if has_male: return 'male'
    if has_female: return 'female'
    return 'neutral'

# ==========================================
# 2. 전체 Split 순회 및 검사
# ==========================================
all_mismatches = []
print(f"🚀 전체 데이터셋 분석을 시작합니다... (대상: {len(target_splits)}개 split)")

for split_name in target_splits:
    print(f"\n📂 Loading Split: [{split_name}] ...")

    try:
        # 해당 split 로드
        ds = load_dataset(dataset_name, split=split_name)
    except Exception as e:
        print(f"⚠️ [{split_name}] 로드 실패 (존재하지 않거나 오류): {e}")
        continue

    print(f"   -> {len(ds)}개의 데이터 검사 시작")

    split_mismatch_count = 0

    for idx, row in enumerate(ds):
        style_text = row.get('style_prompt', "")
        speaker_text = row.get('speaker_prompt', "")

        style_gender = detect_gender(style_text)
        speaker_gender = detect_gender(speaker_text)

        # 성별 불일치 검출 로직
        if style_gender in ['male', 'female'] and speaker_gender in ['male', 'female']:
            if style_gender != speaker_gender:

                # 데이터 저장 준비
                error_data = row.copy()
                error_data['source_split'] = split_name  # 어느 split에서 나왔는지 기록
                error_data['original_row_index'] = idx
                error_data['detected_style_gender'] = style_gender
                error_data['detected_speaker_gender'] = speaker_gender

                all_mismatches.append(error_data)
                split_mismatch_count += 1

                # [알림] 사용자님이 찾으시는 'Style=Male / Speaker=Female' 발견 시 즉시 출력
                if style_gender == 'male' and speaker_gender == 'female':
                    print(f"   🔥 발견! [{split_name} - Row {idx}] Style:Male vs Speaker:Female")

    print(f"   -> 완료. 이 split에서 {split_mismatch_count}개 불일치 발견.")

# ==========================================
# 3. 통합 결과 저장
# ==========================================
output_filename = "gender_mismatch_ALL_SPLITS.csv"

if len(all_mismatches) > 0:
    df_result = pd.DataFrame(all_mismatches)

    # 보기 좋게 컬럼 정렬 (Split, Index, 감지결과를 앞으로)
    cols_order = ['source_split', 'original_row_index', 'detected_style_gender', 'detected_speaker_gender']
    remaining_cols = [c for c in df_result.columns if c not in cols_order]
    df_result = df_result[cols_order + remaining_cols]

    df_result.to_csv(output_filename, index=False, encoding='utf-8-sig')

    print(f"\n🎉 모든 분석 완료!")
    print(f"총 {len(all_mismatches)}개의 불일치 데이터를 찾았습니다.")

    # 유형별 통계 출력
    print("\n[유형별 발견 횟수]")
    print(df_result.groupby(['detected_style_gender', 'detected_speaker_gender']).size())

    print(f"\n결과 파일 저장됨: {output_filename}")
else:
    print("\n✅ 전체 데이터셋에서 성별 불일치가 발견되지 않았습니다.")