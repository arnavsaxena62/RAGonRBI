from sentence_transformers import CrossEncoder, export_dynamic_quantized_onnx_model

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", backend="onnx")
model.save_pretrained("models/reranker")
export_dynamic_quantized_onnx_model(model, "avx2", "models/reranker")