from typing import Sequence, Optional, Any
import numpy as np


def build_sentence_embeddings(
    texts: Sequence[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    model: Optional[Any] = None,
    batch_size: int = 64,
    show_progress_bar: bool = False,
    device: Optional[str] = None,
    layer_indices: Sequence[int] = (4, 5, 6),
) -> np.ndarray:
    # """
    # Generate sentence embeddings by averaging token embeddings from selected
    # Transformer layers of a pretrained SentenceTransformer model.

    # Layer indices are 1-based Transformer layer numbers. For example,
    # (4, 5, 6) selects the last three Transformer layers of all-MiniLM-L6-v2.

    # Token embeddings are mean-pooled using the attention mask, and the
    # resulting sentence embeddings from selected layers are averaged.
    # """

    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            "Please install 'torch' and 'sentence-transformers' to use this function."
        ) from e

    if model is None:
        model = SentenceTransformer(model_name, device=device)

    # SentenceTransformer contains a Transformer module and a pooling module.
    # We need the Transformer output before the usual final sentence pooling.
    transformer = model[0].auto_model
    tokenizer = model[0].tokenizer

    transformer.eval()
    model_device = next(transformer.parameters()).device

    # Hugging Face hidden_states includes:
    # hidden_states[0] = embeddings before Transformer layers
    # hidden_states[1] = output of Transformer layer 1
    # ...
    # Therefore, 1-based layer 4 corresponds to hidden_states[4].
    selected_hidden_state_indices = tuple(int(i) for i in layer_indices)

    if not selected_hidden_state_indices:
        raise ValueError("layer_indices must contain at least one layer index.")

    n_transformer_layers = transformer.config.num_hidden_layers
    if any(i < 1 or i > n_transformer_layers for i in selected_hidden_state_indices):
        raise ValueError(
            f"layer_indices must be between 1 and {n_transformer_layers}; "
            f"got {selected_hidden_state_indices}."
        )

    all_vectors = []

    for start in range(0, len(texts), batch_size):
        batch_texts = list(texts[start:start + batch_size])

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(model_device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = transformer(
                **encoded,
                output_hidden_states=True,
                return_dict=True,
            )

            attention_mask = encoded["attention_mask"].unsqueeze(-1).to(
                outputs.hidden_states[0].dtype
            )

            # Mean-pool token vectors separately for each selected layer.
            layer_sentence_vectors = []
            for layer_idx in selected_hidden_state_indices:
                token_vectors = outputs.hidden_states[layer_idx]
                summed = (token_vectors * attention_mask).sum(dim=1)
                counts = attention_mask.sum(dim=1).clamp(min=1)
                sentence_vectors = summed / counts
                layer_sentence_vectors.append(sentence_vectors)

            # Average sentence vectors from the selected layers.
            batch_vectors = torch.stack(layer_sentence_vectors, dim=0).mean(dim=0)

        all_vectors.append(batch_vectors.cpu().numpy())

    if not all_vectors:
        return np.empty((0, transformer.config.hidden_size), dtype=np.float32)

    return np.concatenate(all_vectors, axis=0).astype(np.float32)
