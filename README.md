# Transformer Encoder-Decoder desde cero para traduccion EN -> ES

Proyecto academico de entrenamiento de un traductor neuronal ingles-espanol usando OPUS Books, OPUS-100 y PyTorch puro.

## Plan breve

1. Dataset: cargar `Helsinki-NLP/opus_books` y `Helsinki-NLP/opus-100` con configuracion `en-es`.
2. Preprocesamiento: extraer `translation`, limpiar textos, normalizar espacios, pasar a minusculas y filtrar oraciones largas.
3. Vocabulario: construir vocabularios propios para origen y destino con `<pad>`, `<sos>`, `<eos>` y `<unk>`.
4. Modelo Transformer: implementar `Seq2SeqTransformer` con embeddings, positional encoding, `nn.Transformer`, decoder causal y manejo de padding.
5. Entrenamiento: usar teacher forcing, `CrossEntropyLoss(ignore_index=PAD_IDX)`, AdamW, validacion por epoca y gradient clipping.
6. Guardado: persistir checkpoints, vocabularios, configuracion y log de entrenamiento por direccion.

## Estructura

```text
translator_transformer_from_scratch/
|-- README.md
|-- requirements.txt
|-- config.py
|-- train.py
|-- prepare_data.py
|-- evaluate_basic.py
`-- src/
    |-- dataset_utils.py
    |-- tokenizer_utils.py
    |-- vocab.py
    |-- dataloader.py
    |-- model.py
    |-- train_utils.py
    `-- save_utils.py
```

## Instalacion

```bash
pip install -r requirements.txt
```

## Entrenamiento

```bash
python train.py
```

La direccion por defecto es:

```python
SRC_LANG = "en"
TGT_LANG = "es"
```

Para entrenar espanol -> ingles, cambia esos valores en `config.py`:

```python
SRC_LANG = "es"
TGT_LANG = "en"
```

Cada direccion guarda archivos en una carpeta separada:

```text
checkpoints/en_es_combined/
```

## Actualizacion: OPUS Books + OPUS-100

El pipeline de datos ahora usa dos fuentes de Hugging Face Datasets:

- `Helsinki-NLP/opus_books`, config `en-es`
- `Helsinki-NLP/opus-100`, config `en-es`

Ambos datasets se normalizan al formato `source_text,target_text,dataset_source`, se combinan, se limpian, se deduplican, se filtran por longitud y se dividen en `train`, `val` y `test`.

Por defecto no hay limite de muestras por dataset ni limite total de muestras: `MAX_OPUS_BOOKS_SAMPLES`, `MAX_OPUS100_SAMPLES` y `MAX_TOTAL_SAMPLES` estan en `None` en `config.py`.

El modelo sigue siendo un Transformer Encoder-Decoder entrenado desde cero en PyTorch. No se usan modelos preentrenados ni Hugging Face Transformers para el modelo.

Los checkpoints anteriores en `checkpoints/en_es/` se conservan. Los nuevos checkpoints del entrenamiento combinado se guardan en:

```text
checkpoints/en_es_combined/
```

## Archivos guardados

Despues de entrenar se guardan:

```text
checkpoints/en_es/best_model.pt
checkpoints/en_es/last_model.pt
checkpoints/en_es/src_vocab.json
checkpoints/en_es/tgt_vocab.json
checkpoints/en_es/config.json
checkpoints/en_es/training_log.csv
```

Para el entrenamiento combinado, los archivos equivalentes se guardan en:

```text
checkpoints/en_es_combined/best_model.pt
checkpoints/en_es_combined/last_model.pt
checkpoints/en_es_combined/src_vocab.json
checkpoints/en_es_combined/tgt_vocab.json
checkpoints/en_es_combined/config.json
checkpoints/en_es_combined/training_log.csv
```

## Verificacion basica de carga

```bash
python evaluate_basic.py
```

Este script solo hace greedy decoding basico para comprobar que el checkpoint y los vocabularios cargan correctamente. No es una interfaz ni un notebook de inferencia completo.

## Demo con Streamlit

Para abrir una demo simple del traductor:

```bash
streamlit run streamlit_app.py
```

La demo carga `checkpoints/en_es_combined/best_model.pt`, permite escribir una frase en ingles y muestra la traduccion al espanol usando greedy decoding o beam search.

## Evaluacion con metricas

Para evaluar el checkpoint sobre el split de validacion:

```bash
python evaluate_metrics.py --max-samples 200 --decoding beam --beam-size 5
```

El script reporta `BLEU`, `chrF`, `ROUGE-1`, `ROUGE-2`, `ROUGE-L`, `exact_match` y `token_accuracy`. Para traduccion, `BLEU` y `chrF` son las metricas mas utiles; ROUGE se incluye como metrica requerida para evaluacion de PLN. `exact_match` y `token_accuracy` son auxiliares y no deben interpretarse como la calidad principal del traductor.

## Limitaciones

- El modelo se entrena desde cero, por lo que requiere mas datos y tiempo que un modelo preentrenado.
- Con pocas epocas y pocos datos, la calidad de traduccion sera limitada.
- El objetivo academico es demostrar el flujo de entrenamiento de un Transformer Encoder-Decoder, no competir con traductores comerciales.
- OPUS Books contiene textos literarios y OPUS-100 agrega datos paralelos de otros dominios; el dominio puede afectar las traducciones.
- La tokenizacion simple por palabras limita el manejo de palabras desconocidas.
- Un sistema mas avanzado usaria BPE, SentencePiece o modelos preentrenados, pero eso queda fuera del alcance actual.

## Notas tecnicas

- No se usa MarianMT, OPUS-MT, NLLB, mBART, T5, BERT, GPT ni Hugging Face Transformers para el modelo.
- `datasets` solo se usa para cargar OPUS Books y OPUS-100.
- Las secuencias usan forma `(batch_size, seq_len)` porque el Transformer se instancia con `batch_first=True`.
- El decoder usa teacher forcing:
  - `tgt_input = tgt[:, :-1]`
  - `tgt_output = tgt[:, 1:]`
- La perdida compara:
  - `logits.reshape(-1, vocab_size)`
  - `tgt_output.reshape(-1)`
- El padding se ignora con `CrossEntropyLoss(ignore_index=tgt_vocab.pad_idx)`.
