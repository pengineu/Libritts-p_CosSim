from transformers import ClapProcessor

MODEL_ID = "laion/clap-htsat-unfused"
processor = ClapProcessor.from_pretrained(MODEL_ID)
print(processor.feature_extractor.sampling_rate)