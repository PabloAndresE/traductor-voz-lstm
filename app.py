"""
Interfaz web (Gradio) del traductor de voz Español -> Inglés.

Tres pestañas: traducción de texto, traducción de voz (Whisper + LSTM) y mapa de atención.
Reutiliza el modelo entrenado. Requiere en el mismo directorio:
  - best_es_en.pt      (pesos del modelo entrenado)
  - sp_es.model         (tokenizador BPE español)
  - sp_en.model         (tokenizador BPE inglés)

Uso:
  pip install torch sentencepiece faster-whisper gradio matplotlib numpy
  python app.py
"""
import re
import unicodedata
import numpy as np
import torch
import torch.nn as nn
import sentencepiece as spm
import matplotlib
matplotlib.use("Agg")               # backend sin ventana (para servidor)
import matplotlib.pyplot as plt
import gradio as gr

# ------------------------------------------------------------------ configuración
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMB, HID, LAYERS = 256, 512, 2

# ------------------------------------------------------------------ preprocesamiento
def normalize(s):
    s = s.lower().strip()
    s = "".join(c for c in unicodedata.normalize("NFC", s))
    s = re.sub(r"([?.!,¿¡])", r" \1 ", s)
    s = re.sub(r"[^a-záéíóúñü0-9?.!,¿¡ ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ------------------------------------------------------------------ vocabulario BPE
class SPVocab:
    def __init__(self, model_path):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.pad, self.unk, self.sos, self.eos = 0, 1, 2, 3
        self.itos = [self.sp.id_to_piece(i) for i in range(self.sp.get_piece_size())]
    def __len__(self):
        return self.sp.get_piece_size()
    def encode(self, s):
        return [self.sos] + self.sp.encode(s, out_type=int) + [self.eos]
    def decode(self, ids):
        ids = [int(i) for i in ids if int(i) not in (self.sos, self.eos, self.pad)]
        return self.sp.decode(ids)

# ------------------------------------------------------------------ modelo
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, pad_idx, num_layers=2, dropout=0.3):
        super().__init__()
        self.hid_dim = hid_dim; self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hid_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc_out = nn.Linear(hid_dim * 2, hid_dim)
        self.fc_h = nn.Linear(hid_dim * 2, hid_dim)
        self.fc_c = nn.Linear(hid_dim * 2, hid_dim)
        self.dropout = nn.Dropout(dropout)
    def forward(self, src):
        emb = self.dropout(self.embedding(src))
        outputs, (h, c) = self.lstm(emb)
        outputs = torch.tanh(self.fc_out(outputs))
        B = src.size(0)
        h = h.view(self.num_layers, 2, B, self.hid_dim)
        c = c.view(self.num_layers, 2, B, self.hid_dim)
        h = torch.tanh(self.fc_h(torch.cat([h[:, 0], h[:, 1]], dim=2)))
        c = torch.tanh(self.fc_c(torch.cat([c[:, 0], c[:, 1]], dim=2)))
        return outputs, (h, c)

class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.W = nn.Linear(hid_dim, hid_dim, bias=False)
    def forward(self, dec_h, enc_outputs, mask):
        score = torch.bmm(self.W(enc_outputs), dec_h.unsqueeze(2)).squeeze(2)
        score = score.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(score, dim=1)
        context = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn

class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, pad_idx, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hid_dim, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.attn = Attention(hid_dim)
        self.fc = nn.Linear(hid_dim * 2, vocab_size)
        self.dropout = nn.Dropout(dropout)
    def forward(self, token, hidden, enc_outputs, mask):
        emb = self.dropout(self.embedding(token).unsqueeze(1))
        out, hidden = self.lstm(emb, hidden)
        dec_h = out.squeeze(1)
        context, attn = self.attn(dec_h, enc_outputs, mask)
        logits = self.fc(torch.cat([dec_h, context], dim=1))
        return logits, hidden, attn

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, src_pad, trg_sos, device):
        super().__init__()
        self.encoder = encoder; self.decoder = decoder
        self.src_pad = src_pad; self.trg_sos = trg_sos; self.device = device

# ------------------------------------------------------------------ cargar artefactos
src_vocab = SPVocab("sp_es.model")
trg_vocab = SPVocab("sp_en.model")
enc = Encoder(len(src_vocab), EMB, HID, src_vocab.pad, num_layers=LAYERS)
dec = Decoder(len(trg_vocab), EMB, HID, trg_vocab.pad, num_layers=LAYERS)
model = Seq2Seq(enc, dec, src_vocab.pad, trg_vocab.sos, DEVICE).to(DEVICE)
model.load_state_dict(torch.load("best_es_en.pt", map_location=DEVICE))
model.eval()

# Whisper (front-end de voz). Carga perezosa para no exigirlo si solo se usa texto.
_asr = None
def get_asr():
    global _asr
    if _asr is None:
        from faster_whisper import WhisperModel
        _asr = WhisperModel("small", device="cuda" if DEVICE.type == "cuda" else "cpu",
                            compute_type="float16" if DEVICE.type == "cuda" else "int8")
    return _asr

# ------------------------------------------------------------------ traducción
@torch.no_grad()
def translate_beam(sentence, beam_width=5, max_len=30):
    ids = torch.tensor([src_vocab.encode(normalize(sentence))]).to(DEVICE)
    mask = (ids != src_vocab.pad)
    enc_outputs, hidden = model.encoder(ids)
    beams = [([trg_vocab.sos], 0.0, hidden)]
    completed = []
    for _ in range(max_len):
        new_beams = []
        for tokens, score, hid in beams:
            if tokens[-1] == trg_vocab.eos:
                completed.append((tokens, score)); continue
            token = torch.tensor([tokens[-1]], device=DEVICE)
            logits, hid2, _ = model.decoder(token, hid, enc_outputs, mask)
            log_probs = torch.log_softmax(logits, dim=1).squeeze(0)
            topk = torch.topk(log_probs, beam_width)
            for lp, idx in zip(topk.values.tolist(), topk.indices.tolist()):
                new_beams.append((tokens + [idx], score + lp, hid2))
        if not new_beams:
            break
        new_beams.sort(key=lambda x: x[1] / (len(x[0]) - 1), reverse=True)
        beams = new_beams[:beam_width]
    completed += [(t, s) for t, s, _ in beams]
    best_seq = max(completed, key=lambda x: x[1] / (len(x[0]) - 1))
    return trg_vocab.decode(best_seq[0])

@torch.no_grad()
def translate_with_attention(sentence, max_len=30):
    enc_ids = src_vocab.encode(normalize(sentence))
    src_tokens = [src_vocab.itos[i] for i in enc_ids]
    ids = torch.tensor([enc_ids]).to(DEVICE)
    mask = (ids != src_vocab.pad)
    enc_outputs, hidden = model.encoder(ids)
    token = torch.tensor([trg_vocab.sos], device=DEVICE)
    out_ids, attns = [], []
    for _ in range(max_len):
        logits, hidden, attn = model.decoder(token, hidden, enc_outputs, mask)
        attns.append(attn.squeeze(0).cpu().numpy())
        nxt = logits.argmax(1)
        if nxt.item() == trg_vocab.eos:
            break
        out_ids.append(nxt.item()); token = nxt
    trg_tokens = [trg_vocab.itos[i] for i in out_ids]
    return src_tokens, trg_tokens, np.array(attns[:len(trg_tokens)]), trg_vocab.decode(out_ids)

def speech_to_translation(audio_path):
    segments, info = get_asr().transcribe(audio_path, language="es", vad_filter=True)
    text = " ".join(s.text.strip() for s in segments).strip()
    if not text:
        return "", ""
    return text, translate_beam(text)

# ------------------------------------------------------------------ funciones de la UI
def ui_texto(sentence):
    return translate_beam(sentence) if sentence and sentence.strip() else ""

def ui_voz(audio_path):
    if audio_path is None:
        return "", ""
    return speech_to_translation(audio_path)

def ui_atencion(sentence):
    if not sentence or not sentence.strip():
        return None, ""
    src_tokens, trg_tokens, attn, traduccion = translate_with_attention(sentence)
    fig, ax = plt.subplots(figsize=(max(6, len(src_tokens) * 0.7),
                                    max(4, len(trg_tokens) * 0.6)))
    cax = ax.matshow(attn, cmap="viridis", aspect="auto"); fig.colorbar(cax)
    ax.set_xticks(range(len(src_tokens))); ax.set_xticklabels(src_tokens, rotation=90)
    ax.set_yticks(range(len(trg_tokens))); ax.set_yticklabels(trg_tokens)
    ax.set_xlabel("Español (fuente)"); ax.set_ylabel("Inglés (generado)")
    plt.tight_layout()
    return fig, traduccion

# ------------------------------------------------------------------ interfaz Gradio
with gr.Blocks(title="Traductor ES→EN (LSTM + atención)") as demo:
    gr.Markdown("# 🗣️ Traductor de voz Español → Inglés\n"
                "Encoder-decoder **LSTM bidireccional con atención y BPE**, entrenado desde cero.")

    with gr.Tab("📝 Texto"):
        t_in = gr.Textbox(label="Español", placeholder="Escribe una frase en español...")
        t_out = gr.Textbox(label="Traducción (inglés)")
        gr.Button("Traducir", variant="primary").click(ui_texto, t_in, t_out)

    with gr.Tab("🎙️ Voz"):
        v_in = gr.Audio(sources=["microphone", "upload"], type="filepath",
                        label="Habla o sube un audio en español")
        v_es = gr.Textbox(label="Transcripción (Whisper)")
        v_en = gr.Textbox(label="Traducción (inglés)")
        gr.Button("Transcribir y traducir", variant="primary").click(ui_voz, v_in, [v_es, v_en])

    with gr.Tab("🔍 Atención"):
        a_in = gr.Textbox(label="Español", placeholder="Frase para visualizar la atención...")
        a_out = gr.Textbox(label="Traducción (inglés)")
        a_plot = gr.Plot(label="Mapa de atención (a qué palabra atendió el modelo)")
        gr.Button("Ver atención", variant="primary").click(ui_atencion, a_in, [a_plot, a_out])

if __name__ == "__main__":
    demo.launch(share=True)      # share=True da un enlace público temporal
