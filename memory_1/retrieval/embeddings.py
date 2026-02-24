"""BERT embeddings for retrieval."""

import torch
from transformers import BertModel, BertTokenizer

MODEL_NAME = "bert-base-uncased"

_tokenizer = None
_model = None


def _get_model():
    global _tokenizer, _model
    if _model is None:
        _model = BertModel.from_pretrained(MODEL_NAME, output_hidden_states=True)
        _model.eval()
        _tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer, _model


def get_bert_embeddings(text: str):
    """Compute BERT token embeddings for text.

    Returns tensor of shape (num_tokens, hidden_dim) - second-to-last layer.
    Caller should convert to numpy if needed for scipy.
    """
    tokenizer, model = _get_model()
    marked_text = "[CLS] " + text + " [SEP]"
    tokenized_text = tokenizer.tokenize(marked_text)
    indexed_tokens = tokenizer.convert_tokens_to_ids(tokenized_text)
    segments_ids = [1] * len(tokenized_text)

    tokens_tensor = torch.tensor([indexed_tokens])
    segments_tensors = torch.tensor([segments_ids])

    with torch.no_grad():
        outputs = model(tokens_tensor, segments_tensors)
        hidden_states = outputs[2]

    token_vecs = hidden_states[-2][0]
    return token_vecs
