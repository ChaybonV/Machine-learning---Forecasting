# Samenvatting – Introductie tot neurale netwerken (les 1 t.e.m. 4)

Leerstof voor het examen: Kaggle *Intro to Deep Learning*, lessen 1–4
(A Single Neuron → Deep Neural Networks → Stochastic Gradient Descent → Overfitting & Underfitting).
Les 5 (Dropout & Batch Normalization) en verder hoef je niet te kennen.

---

## Het grote plaatje in één alinea

Een neuraal netwerk bestaat uit **neuronen** die elk een simpele berekening doen
(`y = w·x + b`). Je groepeert neuronen in **lagen** (dense layers) en zet er een
**activatiefunctie** (ReLU) achter, zodat het netwerk ook niet-lineaire verbanden kan leren.
Het netwerk **leert** door zijn gewichten bij te sturen met een **optimizer** (SGD / Adam),
die een **loss function** (bv. MAE) zo klein mogelijk probeert te maken. Daarna kijk je naar
de **learning curves** (training- en validatieloss) om te zien of het model
**underfit** (te weinig geleerd) of **overfit** (ruis geleerd). Dat los je op met meer of minder
**capaciteit** en met **early stopping**.

---

## Les 1 – Eén neuron (de lineaire eenheid)

| Begrip | Betekenis |
|---|---|
| **Neuron / unit** | Neemt inputs, vermenigvuldigt elk met een gewicht, telt op + bias |
| **Gewicht (w)** | Hoe sterk een input meetelt. Het netwerk *leert* door de gewichten aan te passen |
| **Bias (b)** | Een extra gewicht zonder input (input = 1). Verschuift de output, los van de inputs |
| **Formule (1 input)** | `y = w·x + b` → een rechte |
| **Formule (meerdere inputs)** | `y = w₀x₀ + w₁x₁ + w₂x₂ + b` → 2 inputs = een vlak, meer = een hypervlak |

- Een model met één neuron is een **lineair model** (hetzelfde als lineaire regressie).
- Voorbeeld (80 Cereals): `w = 2.5`, `b = 90`, sugars = 5 → calories = 2.5·5 + 90 = **102.5**.

**Keras-code:**
```python
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Dense(units=1, input_shape=[3])   # 3 features → 1 output
])
```
- `units` = aantal outputs/neuronen in de laag.
- `input_shape` = **aantal features** (kolommen **zonder** het target!) → `[aantal_kolommen]`.
  Het is een lijst omdat bv. afbeeldingen meerdere dimensies hebben: `[hoogte, breedte, kanalen]`.
- **Gewichten opvragen:** `w, b = model.weights`. Voor het trainen zijn de gewichten **willekeurig** en staat de bias op 0.
- Keras slaat gewichten (en data) op als **tensors** (een soort NumPy-array, maar geschikt voor GPU/TPU).

> **Typische examenvraag:** Red Wine heeft 12 kolommen, het target is `quality` → `input_shape = [11]`.
> Concrete heeft 9 kolommen, het target is `CompressiveStrength` → `input_shape = [8]`.

---

## Les 2 – Diepe neurale netwerken

| Begrip | Betekenis |
|---|---|
| **Dense layer** | Een laag neuronen die allemaal dezelfde inputs krijgen (*fully connected*) |
| **Hidden layer** | Een laag tussen input en output. Je ziet haar output nooit rechtstreeks |
| **Activatiefunctie** | Een niet-lineaire functie op de output van een laag |
| **ReLU** (rectifier) | `max(0, x)`: negatieve waarden worden 0. Zet een "knik" in de data |
| **Output layer (regressie)** | 1 neuron **zonder** activatie (lineair) → voorspelt een willekeurig getal |

**Waarom activatiefuncties?** Twee dense layers zonder iets ertussen zijn niet beter dan één
dense layer: zonder activatie leer je alleen **lineaire** verbanden (rechten en vlakken). Pas met
een activatie zoals ReLU kan het netwerk **curves** leren.

- Een neuron met ReLU = **Rectified Linear Unit** → output = `max(0, w·x + b)`.
- Varianten van ReLU: `elu`, `selu`, `swish`. ReLU is een goed startpunt.
- Bij **classificatie** heeft de outputlaag wél een activatie nodig. Bij regressie niet.

**Keras-code:**
```python
model = keras.Sequential([
    layers.Dense(512, activation='relu', input_shape=[8]),  # hidden 1 (input_shape enkel in 1e laag)
    layers.Dense(512, activation='relu'),                   # hidden 2
    layers.Dense(512, activation='relu'),                   # hidden 3
    layers.Dense(1),                                        # output, lineair
])
```
De activatie mag ook in een aparte laag staan. Dit is **volledig equivalent**:
```python
layers.Dense(32),
layers.Activation('relu'),
```
(Dat is nodig als je er een andere laag tussen wilt zetten, bv. batch normalization in les 5.)

> Zet alle lagen in **één lijst** `[laag, laag, ...]` binnen `Sequential`.

---

## Les 3 – Stochastic Gradient Descent (hoe een netwerk leert)

Om te trainen heb je, naast de trainingsdata, twee dingen nodig:

1. **Loss function**: meet hoe ver de voorspelling van de echte waarde ligt (*wat* moet het netwerk oplossen).
2. **Optimizer**: past de gewichten aan om de loss te verkleinen (*hoe* het dat oplost).

### Loss functions (regressie)
- **MAE** (Mean Absolute Error): het gemiddelde van `|y_true − y_pred|`. Dat is de gemiddelde afstand tussen de curve en de datapunten.
- Andere: **MSE** (Mean Squared Error) en **Huber loss**.
- Lager = beter.

### SGD: één trainingsstap
1. Neem een **steekproef** van de trainingsdata en laat ze door het netwerk lopen (voorspellingen maken).
2. Meet de **loss** tussen de voorspellingen en de echte waarden.
3. Pas de gewichten aan in de richting die de loss **kleiner** maakt.

Herhaal dit tot de loss niet meer daalt.

| Begrip | Betekenis |
|---|---|
| **Minibatch / batch** | De steekproef van de data die per stap gebruikt wordt |
| **Batch size** | Hoeveel rijen er in één batch zitten |
| **Epoch** | Eén volledige ronde door alle trainingsdata. Het aantal epochs = hoe vaak het netwerk elk voorbeeld ziet |
| **Learning rate** | Hoe groot elke aanpassing van de gewichten is |
| **Adam** | Een SGD-variant met een **adaptieve learning rate**, "self-tuning". Een goede standaardkeuze |

### Effect van learning rate en batch size
- **Kleine batch** → updates en loss curves met **meer ruis** (kleine steekproef = ruwe schatting).
- **Kleine learning rate** → kleine stapjes, dus trager convergeren.
- **Grote learning rate** → sneller, maar het model "settelt" minder goed in het minimum.
  Als de learning rate **te groot** is (bv. 0.99), mislukt de training volledig.
- Learning rate en batch size hebben het **grootste effect** op hoe SGD traint.

### Learning curve lezen (alleen de trainingsloss)
- De curve wordt **horizontaal** → het model heeft geleerd wat het kan en langer trainen heeft geen zin.
- De curve **daalt nog** → langer trainen kan helpen.

### Keras-code
```python
model.compile(optimizer='adam', loss='mae')

history = model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    batch_size=256,
    epochs=10,
)

history_df = pd.DataFrame(history.history)   # loss per epoch
history_df['loss'].plot()
```

**Data voorbereiden:** neurale netwerken werken het best als de features op een
**gemeenschappelijke schaal** staan. In de cursus gebeurt dat op twee manieren:
- **Min-max scaling** naar [0, 1]: `(x − min) / (max − min)` (Red Wine)
- **StandardScaler** (gemiddelde 0, std 1) voor numerieke features en **OneHotEncoder** voor categorische features (Fuel, Spotify)
- Gebruik `fit_transform` op de **trainset** en alleen `transform` op de **validatieset**.

---

## Les 4 – Overfitting en underfitting ⭐ (het belangrijkste hoofdstuk)

### Signal vs. noise
- **Signal**: het deel van de data dat **generaliseert**, dus helpt bij nieuwe data.
- **Noise**: het deel dat alleen geldt voor de trainingsdata (toevallige schommelingen, nutteloze patronen).

### Learning curves = trainingsloss én validatieloss per epoch
- De **trainingsloss** daalt als het model signal **of** noise leert.
- De **validatieloss** daalt **alleen** als het model **signal** leert.
- Dus: leert het model noise, dan ontstaat er een **kloof (gap)** tussen de curves.
  **Hoe groter de kloof, hoe meer noise het model geleerd heeft.**

Het model ruilt altijd wat noise in voor meer signal. Zolang die ruil voordelig is, daalt de
validatieloss. Op een gegeven moment draait dat om en gaat de validatieloss **stijgen**.

| | **Underfitting** | **Overfitting** |
|---|---|---|
| Oorzaak | Te weinig **signal** geleerd | Te veel **noise** geleerd |
| Learning curves | Kleine kloof, val_loss blijft dalen of vlak, de loss is nog vrij hoog | val_loss gaat **stijgen** terwijl de trainingsloss blijft dalen, de kloof groeit |
| Oplossing | Meer **capaciteit**, langer trainen | Minder capaciteit, **early stopping** (later ook dropout) |

### Capaciteit
**Capaciteit** = de grootte en complexiteit van de patronen die een model kan leren.
Bij neurale netwerken hangt dat af van **hoeveel neuronen** er zijn en **hoe ze verbonden** zijn.
- **Breder** = meer units per laag → makkelijker om **lineaire** verbanden te leren.
- **Dieper** = meer lagen → beter voor **niet-lineaire** verbanden.
- Underfit het model? Verhoog dan de capaciteit.

```python
model  = keras.Sequential([layers.Dense(16, activation='relu'), layers.Dense(1)])
wider  = keras.Sequential([layers.Dense(32, activation='relu'), layers.Dense(1)])
deeper = keras.Sequential([layers.Dense(16, activation='relu'),
                           layers.Dense(16, activation='relu'), layers.Dense(1)])
```

### Early stopping
Stop met trainen zodra de **validatieloss niet meer daalt** en zet de gewichten terug naar het
**minimum**.
- Het voorkomt **overfitting** (niet te lang trainen).
- Het voorkomt ook **underfitting** (niet te kort trainen): zet `epochs` gewoon hoog, en early stopping regelt de rest.

In Keras gaat dat via een **callback**: een functie die tijdens het trainen geregeld wordt
uitgevoerd (bij early stopping na elk epoch).

```python
from tensorflow.keras import callbacks

early_stopping = callbacks.EarlyStopping(
    min_delta=0.001,           # minimale verandering die als verbetering telt
    patience=20,               # zoveel epochs wachten zonder verbetering → stoppen
    restore_best_weights=True, # het beste model (laagste val_loss) houden
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_valid, y_valid),
    batch_size=256,
    epochs=500,                 # bewust hoog: early stopping stopt zelf
    callbacks=[early_stopping], # callbacks in een LIJST
    verbose=0,
)
history_df = pd.DataFrame(history.history)
history_df.loc[:, ['loss', 'val_loss']].plot()
print("Minimum Validation Loss:", history_df['val_loss'].min())
```
Betekenis: *"Is er de voorbije 20 epochs geen verbetering van minstens 0.001 in de val_loss,
stop dan en hou het beste model."* Met `min_delta` en `patience` maak je onderscheid tussen
echte overfitting en toevallige schommelingen per batch.

### De Spotify-oefening (verloop dat je moet kunnen uitleggen)
1. **Lineair model** (`Dense(1)`): de kloof is klein en de val_loss stijgt nooit → **underfitting**. Probeer meer capaciteit.
2. **Meer capaciteit** (`Dense(128, relu)` → `Dense(64, relu)` → `Dense(1)`): de val_loss stijgt al vroeg terwijl de trainingsloss blijft dalen → **overfitting**.
3. **Early stopping** (patience=5, min_delta=0.001, restore_best_weights=True): de training stopt zodra het model begint te overfitten, en dankzij `restore_best_weights` hou je het model met de laagste val_loss. Dat is **een verbetering**.

Extra: de Spotify-data wordt **gegroepeerd** gesplitst per artiest (`GroupShuffleSplit`), zodat
alle nummers van één artiest in dezelfde set zitten. Zo voorkom je **leakage** van signal tussen
de train- en validatieset.

---

## Spiekbriefje: woordenlijst

| Term | In één zin |
|---|---|
| Deep learning | Machine learning met diepe stapels berekeningen (veel lagen) |
| Neuron / unit | `y = Σ wᵢxᵢ + b` |
| Weight / bias | De leerbare parameters van het netwerk |
| Dense layer | Een laag neuronen met dezelfde inputs |
| Hidden layer | Een laag tussen input en output |
| Activation function | Een niet-lineaire functie na een laag (ReLU = `max(0,x)`) |
| `input_shape` | `[aantal features]` zonder het target |
| Loss function | Meet de fout van het model (MAE, MSE, Huber) |
| Optimizer | Past de gewichten aan om de loss te minimaliseren (SGD, Adam) |
| Minibatch | De steekproef van de data voor één trainingsstap |
| Epoch | Eén volledige ronde door de trainingsdata |
| Learning rate | De grootte van de stapjes bij het bijsturen van de gewichten |
| Learning curves | Training- en validatieloss per epoch |
| Underfitting | Te weinig signal geleerd: de loss kan lager |
| Overfitting | Noise geleerd: val_loss stijgt, de kloof met de trainingsloss groeit |
| Capacity | Hoe complex de patronen zijn die het model kan leren (breder/dieper) |
| Early stopping | Stoppen als val_loss niet meer daalt en het beste model terugzetten |
| Callback | Een functie die Keras tijdens het trainen uitvoert (bv. na elk epoch) |

## Keras-workflow in 4 stappen
1. **Definiëren:** `model = keras.Sequential([...])`
2. **Compileren:** `model.compile(optimizer='adam', loss='mae')`
3. **Trainen:** `history = model.fit(X, y, validation_data=..., batch_size=..., epochs=..., callbacks=[...])`
4. **Evalueren:** `pd.DataFrame(history.history)[['loss','val_loss']].plot()` en de curves interpreteren
