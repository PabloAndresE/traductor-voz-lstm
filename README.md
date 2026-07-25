# Traductor de voz Español → Inglés (LSTM + atención + BPE)

Proyecto final del curso de **Deep Learning**. Sistema de traducción de voz que encadena
reconocimiento de voz pre-entrenado con un **traductor neuronal entrenado desde cero** en
PyTorch: un encoder-decoder **LSTM bidireccional de 2 capas con atención de Luong** y
tokenización por subpalabras (**BPE**).

**Autor:** Pablo Andrés Encalada

---

## Arquitectura

```
 Voz (español)
   → Whisper (pre-entrenado)        [reconocimiento de voz → texto]
   → LSTM seq2seq + atención (BPE)  [traducción — modelo propio]
   →  Texto en inglés
```

El componente de deep learning desarrollado y evaluado es el **traductor**:

- **Tokenización:** BPE (SentencePiece), 8.000 subpalabras por idioma.
- **Encoder:** LSTM bidireccional, 2 capas, hidden 512, embedding 256.
- **Atención:** Luong (general), con máscara de padding.
- **Decoder:** LSTM 2 capas, autoregresivo, combina estado + contexto.
- **Entrenamiento:** teacher forcing, CrossEntropy, Adam, gradient clipping, scheduler y
  early stopping.
- **Inferencia:** greedy y beam search.
- ~27,3 M de parámetros.

Whisper (faster-whisper) es solo el front-end de audio. **MarianMT** se usa como línea base.

---

## Resultados

Evaluado sobre 3.000 pares de validación (en dominio), con BLEU (sacrebleu).

| Modelo | BLEU |
|---|---|
| **LSTM propio (este trabajo)** | **57.1** |
| MarianMT (Transformer pre-entrenado, baseline) | 64.4 |

Perplexity de validación ≈ 3.4. El modelo propio alcanza ~90% del BLEU del baseline en dominio,
pese a entrenarse desde cero con datos y cómputo limitados. La tokenización BPE fue la mejora de
mayor impacto (BLEU 39.7 → 57.1 frente al vocabulario por palabras).

---

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                     # interfaz web (Gradio): texto, voz y mapa de atención
└── notebook/
    └── traductor_lstm.ipynb   # notebook completo: datos, entrenamiento, evaluación, voz
```

Artefactos generados al entrenar (no versionados; ver `.gitignore`):
`best_es_en.pt`, `sp_es.model`, `sp_en.model`.

---

## Requisitos

```bash
pip install -r requirements.txt
```

Se recomienda GPU para el entrenamiento. El dataset (corpus paralelo ES-EN de Anki/Tatoeba)
se descarga automáticamente al ejecutar el notebook.

---

## Uso

### 1. Entrenar el modelo

Abre `notebook/traductor_lstm.ipynb` en Google Colab (o Jupyter con GPU) y ejecuta las celdas
en orden. Al terminar habrá generado los artefactos `best_es_en.pt`, `sp_es.model` y
`sp_en.model`, y reproducido los resultados del informe (curvas de pérdida, BLEU, mapa de
atención).

### 2. Lanzar la interfaz

Con los tres artefactos en el directorio, ejecuta:

```bash
python app.py
```

Abre una interfaz web con tres pestañas:
- **Texto:** escribe una frase en español y obtén su traducción.
- **Voz:** habla por el micrófono o sube un audio; Whisper transcribe y el modelo traduce.
- **Atención:** visualiza a qué palabras del español atendió el modelo al generar cada palabra.

---

## Limitaciones

- Traduce en una sola dirección (español → inglés).
- La calidad decae en frases largas y multicláusula, y fuera del dominio conversacional del
  corpus de entrenamiento.
- La traducción de voz "en vivo" es por bloques (no streaming continuo puro).

Mejoras futuras: entrenar la dirección inversa (en→es), un mecanismo de *coverage* para reducir
repeticiones, más datos de dominios variados, y comparar contra un Transformer propio.

---

## Datos y créditos

Corpus paralelo español-inglés de [Tatoeba](https://tatoeba.org) vía
[ManyThings.org/anki](https://www.manythings.org/anki/). Reconocimiento de voz con
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). Línea base:
[Helsinki-NLP/opus-mt-es-en](https://huggingface.co/Helsinki-NLP/opus-mt-es-en).
