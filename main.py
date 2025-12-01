import torch
from transformers import ClapModel, ClapProcessor
from datasets import load_dataset, Audio
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn.functional as F

# --- 설정 ---
DATASET_ID = "tictap11/libritts_p_dataset_20250821_095157"
SPLIT_NAME = "train.clean.100"
MODEL_ID = "laion/clap-htsat-unfused"
BATCH_SIZE = 64
NUM_WORKERS = 4
TEXT_COLUMN_1 = "style_prompt"
TEXT_COLUMN_2 = "speaker_prompt"
AUDIO_COLUMN = "audio"
OUTPUT_FILE = "clap_embeddings_with_template_clean100.pt" # 저장할 파일명

TEXT_PREFIX = " The speaker’s identity can be described as "

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"Using device: {device}")

    # 모델 로드
    model = ClapModel.from_pretrained(MODEL_ID).to(device)
    processor = ClapProcessor.from_pretrained(MODEL_ID)
    model.eval()

    # 데이터셋 로드
    print(f"Loading dataset: {DATASET_ID} ({SPLIT_NAME})")
    dataset = load_dataset(DATASET_ID, split=SPLIT_NAME)
    dataset = dataset.cast_column(AUDIO_COLUMN, Audio(sampling_rate=48000))

    # Collate Function
    def collate_fn(batch):
        audio_arrays = [x[AUDIO_COLUMN]["array"] for x in batch]
        # style_prompt + template + speaker_prompt
        texts = [str(x[TEXT_COLUMN_1].split(';')[0]).strip() + TEXT_PREFIX + str(x[TEXT_COLUMN_2]) for x in batch]

        text_inputs = processor.tokenizer(text=texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        audio_inputs = processor.feature_extractor(raw_speech=audio_arrays, sampling_rate=48000, padding=True, return_tensors="pt")

        return {**text_inputs, **audio_inputs}, texts # 원본 텍스트도 저장하기 위해 반환

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_fn)

    # 저장할 리스트
    all_audio_embeds = []
    all_text_embeds = []
    all_texts = []

    print("Extracting embeddings...")
    with torch.no_grad():
        for inputs, raw_texts in tqdm(loader):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)

            # 정규화 후 CPU로 이동하여 리스트에 저장 (GPU 메모리 절약)
            audio_norm = F.normalize(outputs.audio_embeds, p=2, dim=1).cpu()
            text_norm = F.normalize(outputs.text_embeds, p=2, dim=1).cpu()

            all_audio_embeds.append(audio_norm)
            all_text_embeds.append(text_norm)
            all_texts.extend(raw_texts)

    # 하나의 큰 텐서로 합치기
    print("Concatenating tensors...")
    final_audio_embeds = torch.cat(all_audio_embeds, dim=0)
    final_text_embeds = torch.cat(all_text_embeds, dim=0)

    # 파일로 저장
    print(f"Saving to {OUTPUT_FILE}...")
    torch.save({
        "audio_embeds": final_audio_embeds,
        "text_embeds": final_text_embeds,
        "texts": all_texts
    }, OUTPUT_FILE)

    print("Done!")

if __name__ == "__main__":
    main()