/* =========================================================
   PERSONALIZATION CONFIG — Edit these values to make it yours
   ========================================================= */
const PORTFOLIO_CONFIG = {
  brandHTML: 'NEURAL<span class="accent-cyan">//</span>FOLIO',
  footerName: "AI / ML & Cloud Engineering Portfolio",
  role: "AI / ML & CLOUD ENGINEER",
  email: "your.email@example.com",
  githubUrl: "https://github.com/your-username",
  summary:
    "A curated engineering portfolio generated directly from active Deep Learning, Computer Vision, Transformer/LLM, Statistical Modeling, and Cloud Security projects — featuring verified training curves, interactive model architectures, and live pipeline inspectors."
};

/* =========================================================
   VERIFIED DATA FROM F:\projects
   ========================================================= */

// Real 21-epoch Keras CNN history from Copy of ComputerVision3.ipynb (Cell 13)
const CV3_HISTORY = [
  { epoch: 1, loss: 0.6116, acc: 0.6654, valLoss: 0.4342, valAcc: 0.8177 },
  { epoch: 2, loss: 0.3808, acc: 0.8555, valLoss: 0.3884, valAcc: 0.8333 },
  { epoch: 3, loss: 0.2957, acc: 0.8919, valLoss: 0.2189, valAcc: 0.9115 },
  { epoch: 4, loss: 0.2749, acc: 0.8984, valLoss: 0.2547, valAcc: 0.9115 },
  { epoch: 5, loss: 0.2353, acc: 0.9180, valLoss: 0.2859, valAcc: 0.8802 },
  { epoch: 6, loss: 0.2112, acc: 0.9258, valLoss: 0.3115, valAcc: 0.8906 },
  { epoch: 7, loss: 0.2050, acc: 0.9271, valLoss: 0.2334, valAcc: 0.9427 },
  { epoch: 8, loss: 0.1821, acc: 0.9271, valLoss: 0.2541, valAcc: 0.9062 },
  { epoch: 9, loss: 0.1801, acc: 0.9362, valLoss: 0.1917, valAcc: 0.9167 },
  { epoch: 10, loss: 0.1535, acc: 0.9375, valLoss: 0.2675, valAcc: 0.8906 },
  { epoch: 11, loss: 0.1688, acc: 0.9362, valLoss: 0.1597, valAcc: 0.9427 },
  { epoch: 12, loss: 0.1462, acc: 0.9453, valLoss: 0.1518, valAcc: 0.9427 },
  { epoch: 13, loss: 0.1478, acc: 0.9466, valLoss: 0.1346, valAcc: 0.9583 },
  { epoch: 14, loss: 0.1425, acc: 0.9531, valLoss: 0.1733, valAcc: 0.9479 },
  { epoch: 15, loss: 0.1100, acc: 0.9661, valLoss: 0.1616, valAcc: 0.9427 },
  { epoch: 16, loss: 0.1265, acc: 0.9583, valLoss: 0.1201, valAcc: 0.9635 },
  { epoch: 17, loss: 0.0972, acc: 0.9622, valLoss: 0.2725, valAcc: 0.9167 },
  { epoch: 18, loss: 0.1097, acc: 0.9661, valLoss: 0.1539, valAcc: 0.9531 },
  { epoch: 19, loss: 0.0827, acc: 0.9727, valLoss: 0.1392, valAcc: 0.9635 },
  { epoch: 20, loss: 0.0912, acc: 0.9805, valLoss: 0.2067, valAcc: 0.9010 },
  { epoch: 21, loss: 0.1075, acc: 0.9688, valLoss: 0.1052, valAcc: 0.9635 }
];

// Architecture explorer for CVV\code1.ipynb + Untitled0.ipynb + project 01.ipynb
const ARCHITECTURES = {
  resnet50: {
    status: "OPEN NOTEBOOK · ENV PENDING",
    badgeClass: "badge--amber",
    stages: [
      {
        stage: "STAGE 01 // INPUT",
        name: "RGB Vehicle Image",
        shape: "224 × 224 × 3",
        desc: "Loads categorized car images from Datasets/train and Datasets/test via Keras flow_from_directory in batches of 32. Local CVV workspace currently contains Datasets/Datasets/Test/audi (2 images).",
        code: `training_set = train_datagen.flow_from_directory(\n  'Datasets/train',\n  target_size=(224, 224),\n  batch_size=32,\n  class_mode='categorical'\n)`
      },
      {
        stage: "STAGE 02 // AUGMENTATION",
        name: "ImageDataGenerator",
        shape: "rescale + affine",
        desc: "Normalizes pixel intensities to [0, 1] and applies real-time geometric augmentation (shear, zoom, and horizontal flips) on the training stream to improve generalization across vehicle angles.",
        code: `train_datagen = ImageDataGenerator(\n  rescale=1./255,\n  shear_range=0.2,\n  zoom_range=0.2,\n  horizontal_flip=True\n)`
      },
      {
        stage: "STAGE 03 // BACKBONE",
        name: "ResNet50 (Frozen)",
        shape: "ImageNet Weights",
        desc: "Uses pretrained ResNet50 without the top classification head (include_top=False). All convolutional layers are frozen so pretrained residual visual features are reused efficiently.",
        code: `resnet = ResNet50(\n  input_shape=[224, 224, 3],\n  weights='imagenet',\n  include_top=False\n)\nfor layer in resnet.layers:\n  layer.trainable = False`
      },
      {
        stage: "STAGE 04 // HEAD",
        name: "Flatten → Softmax",
        shape: "Dense(num_classes)",
        desc: "Flattens deep spatial feature maps from ResNet50 and routes them into a dynamically sized Dense softmax layer matched to the number of class subdirectories detected via glob.",
        code: `folders = glob('Datasets/train/*')\nx = Flatten()(resnet.output)\nprediction = Dense(\n  len(folders), activation='softmax'\n)(x)\nmodel = Model(inputs=resnet.input, outputs=prediction)`
      },
      {
        stage: "STAGE 05 // TRAINING",
        name: "Adam · 50 Epochs",
        shape: "Cat. Crossentropy",
        desc: "Compiles with Adam optimizer and categorical cross-entropy loss, trains for 50 epochs, saves LossVal_loss and AccVal_acc diagnostic plots, and evaluates final test accuracy.",
        code: `model.compile(\n  loss='categorical_crossentropy',\n  optimizer='adam',\n  metrics=['accuracy']\n)\n# fit for 50 epochs, then:\ntest_loss, test_accuracy = model.evaluate(test_set)`
      }
    ]
  },
  vgg16: {
    status: "COLAB EXPERIMENT · 2 CLASSES",
    badgeClass: "badge--cyan",
    stages: [
      {
        stage: "STAGE 01 // INPUT",
        name: "car_dataset-master",
        shape: "224 × 224 × 3",
        desc: "Binary vehicle classification dataset mounted from Google Drive (archive.zip). Confirmed output in project 01.ipynb: Number of classes: 2.",
        code: `train_data = '/content/car_dataset-master/train'\nvalid_data = '/content/car_dataset-master/valid'\nnum_classes = len(os.listdir(train_data))  # 2`
      },
      {
        stage: "STAGE 02 // AUGMENTATION",
        name: "Heavy Augmentation",
        shape: "±30° rot + shift",
        desc: "Applies stronger augmentation than ResNet50: rotation_range=30, width/height shifts (0.2), shear (0.2), zoom (0.2), and horizontal flip.",
        code: `train_data_gen = ImageDataGenerator(\n  rescale=1./255, rotation_range=30,\n  width_shift_range=0.2, height_shift_range=0.2,\n  shear_range=0.2, zoom_range=0.2,\n  horizontal_flip=True\n)`
      },
      {
        stage: "STAGE 03 // BACKBONE",
        name: "VGG16 (Partial Freeze)",
        shape: "layers[:17] frozen",
        desc: "Freezes the first 17 layers of pretrained ImageNet VGG16 while keeping the deepest convolutional block trainable for fine-grained adaptation.",
        code: `model_init = VGG16(\n  include_top=False, weights='imagenet',\n  input_shape=(224, 224, 3)\n)\nfor layer in model_init.layers[:17]:\n  layer.trainable = False`
      },
      {
        stage: "STAGE 04 // HEAD",
        name: "Dense 512 + Dropout",
        shape: "Dropout(0.5)",
        desc: "Adds a 512-unit ReLU hidden layer with 50% dropout regularization before the 2-class softmax output to curb overfitting on smaller image splits.",
        code: `x = Flatten()(model_init.output)\nx = Dense(512, activation='relu')(x)\nx = Dropout(0.5)(x)\npredictions = Dense(2, activation='softmax')(x)`
      },
      {
        stage: "STAGE 05 // TRAINING",
        name: "Adam (lr = 1e-4)",
        shape: "10 Epochs",
        desc: "Uses a conservative 1e-4 learning rate tailored for partial transfer fine-tuning across 10 epochs with validation generator tracking.",
        code: `adam = Adam(learning_rate=0.0001)\nmodel.compile(\n  optimizer=adam,\n  loss='categorical_crossentropy',\n  metrics=['accuracy']\n)`
      }
    ]
  },
  alexnet: {
    status: "FROM-SCRATCH COMPARISON",
    badgeClass: "badge--violet",
    stages: [
      {
        stage: "STAGE 01 // INPUT",
        name: "Rescaled Tensor",
        shape: "224 × 224 × 3",
        desc: "Shared Datasets/train & Datasets/test pipeline inside Untitled0.ipynb to compare classical CNN architectures against transfer learning backbones.",
        code: `train_datagen = ImageDataGenerator(rescale=1./255)\ntest_datagen = ImageDataGenerator(rescale=1./255)`
      },
      {
        stage: "STAGE 02 // CONV 1",
        name: "11×11 Strided Conv",
        shape: "96 filters · s=4",
        desc: "Large receptive field first layer inspired by classic AlexNet, capturing broad vehicular silhouettes and edges early in the stack.",
        code: `model.add(Conv2D(\n  filters=96, input_shape=(224,224,3),\n  kernel_size=(11,11), strides=(4,4),\n  padding='valid', activation='relu'\n))`
      },
      {
        stage: "STAGE 03 // NORM & POOL",
        name: "BatchNorm + MaxPool",
        shape: "2×2 stride 2",
        desc: "Modernizes classic AlexNet LRN with BatchNormalization for smoother gradient flow, followed by spatial downsampling via MaxPooling2D.",
        code: `model.add(BatchNormalization())\nmodel.add(MaxPooling2D(\n  pool_size=(2,2), strides=(2,2)\n))`
      },
      {
        stage: "STAGE 04 // COMPARISON",
        name: "3-Layer Custom CNN",
        shape: "32 → 64 → 128",
        desc: "Untitled0.ipynb also benchmarks a lighter 3-block CNN (32 → 64 → 128 3×3 filters) with Dropout to weigh training speed against representational capacity.",
        code: `model.add(Conv2D(32, (3,3), activation='relu'))\nmodel.add(MaxPooling2D((2,2)))\nmodel.add(Conv2D(64, (3,3), activation='relu'))\nmodel.add(Conv2D(128, (3,3), activation='relu'))`
      }
    ]
  },
  mlp: {
    status: "BASELINE REFERENCE",
    badgeClass: "badge--magenta",
    stages: [
      {
        stage: "STAGE 01 // FLATTEN",
        name: "Raw Pixel Vector",
        shape: "150,528 features",
        desc: "Flattens 224×224×3 images immediately into a 1D vector — intentionally omitting spatial convolutions to establish a traditional neural network baseline.",
        code: `model = Sequential()\nmodel.add(Flatten(input_shape=(224, 224, 3)))`
      },
      {
        stage: "STAGE 02 // HIDDEN 1",
        name: "Dense 512 (ReLU)",
        shape: "Fully Connected",
        desc: "High-parameter dense projection layer serving as the baseline comparison against parameter-efficient convolutional feature extractors.",
        code: `model.add(Dense(512, activation='relu'))`
      },
      {
        stage: "STAGE 03 // HIDDEN 2",
        name: "Dense 256 (ReLU)",
        shape: "Fully Connected",
        desc: "Compresses representation to 256 units before class probability scoring.",
        code: `model.add(Dense(256, activation='relu'))`
      },
      {
        stage: "STAGE 04 // OUTPUT",
        name: "Softmax Head",
        shape: "num_classes",
        desc: "Maps hidden activations to categorical probabilities across detected dataset folders.",
        code: `num_classes = len(training_set.class_indices)\nmodel.add(Dense(num_classes, activation='softmax'))`
      }
    ]
  }
};

// Real outputs extracted from Copy of LLM_Applications.ipynb
const NLP_TASKS = {
  sentiment: {
    model: "distilbert-base-uncased-finetuned-sst-2-english",
    task: "text-classification",
    sample: `"Hey Jack, I just wanted to flag something with you. Last week when you said that you didn't want to watch the move Twilight with me, even in jest, it kind of got under my skin..."`,
    render: () => `
      <div class="nlp-output-card">
        <div class="nlp-output-row">
          <span class="badge badge--magenta">NEGATIVE</span>
          <span class="mono-val">confidence: <strong class="accent-magenta">91.30%</strong></span>
        </div>
        <div class="meter"><div class="meter__fill" style="width: 91.3%"></div></div>
        <div class="mono-dim" style="margin-top:0.5rem;">Raw score: 0.912986</div>
      </div>`
  },
  ner: {
    model: "dbmdz/bert-large-cased-finetuned-conll03-english",
    task: "ner (aggregation_strategy='simple')",
    sample: `"Hey <span class='entity-chip entity-chip--per'>Jack <small>PER 98.9%</small></span>, ... didn't want to watch the move <span class='entity-chip entity-chip--misc'>Twilight <small>MISC 99.7%</small></span> with me ... — <span class='entity-chip entity-chip--per'>Sophie <small>PER 61.5%</small></span>"`,
    render: () => `
      <div class="nlp-output-card">
        <div class="nlp-output-row"><span><strong>Jack</strong></span><span class="badge badge--cyan">PER · 0.989</span></div>
        <div class="nlp-output-row"><span><strong>Twilight</strong></span><span class="badge badge--magenta">MISC · 0.997</span></div>
        <div class="nlp-output-row" style="margin-bottom:0;"><span><strong>Sophie</strong></span><span class="badge badge--cyan">PER · 0.615</span></div>
      </div>`
  },
  qa: {
    model: "distilbert-base-cased-distilled-squad",
    task: "question-answering",
    sample: `Question: <strong>"What movie did Jack not watch?"</strong>`,
    render: () => `
      <div class="nlp-output-card">
        <div class="nlp-output-row">
          <span class="mono-dim">Extracted Span [115:123]</span>
          <span class="badge badge--emerald">SCORE 98.3%</span>
        </div>
        <div style="font-size:1.15rem; font-weight:700; color:var(--cyan);">"Twilight"</div>
        <div class="meter" style="margin-top:0.55rem;"><div class="meter__fill" style="width:98.3%; background:linear-gradient(90deg, var(--cyan), var(--emerald));"></div></div>
      </div>`
  },
  summary: {
    model: "sshleifer/distilbart-cnn-12-6",
    task: "summarization (max_length=45)",
    sample: `Input: Multi-paragraph message from Sophie to Jack about watching Twilight vs. basketball games.`,
    render: () => `
      <div class="nlp-output-card">
        <div class="mono-label" style="margin-bottom:0.4rem;">GENERATED SUMMARY</div>
        <div style="color:var(--text-primary); font-size:0.9rem; line-height:1.55;">
          "Sophie wrote to Jack that he didn't want to watch Twilight with her. Sophie said she
          felt hypocritical when he made her watch basketball games with him."
        </div>
      </div>`
  }
};

// Real data from F:\projects\cloud\Visualization of Insider Threat Cases.py
const THREAT_DATA = [
  { label: "Data Theft", count: 40, color: "#00f0ff" },
  { label: "Sabotage", count: 25, color: "#a855f7" },
  { label: "Unauthorized Access", count: 20, color: "#ff2e88" },
  { label: "Privilege Misuse", count: 15, color: "#10f5a0" }
];

// Curated high-value projects mapped strictly to real files
const PROJECTS = [
  {
    id: "cvv-resnet50",
    domain: "cv",
    category: "Computer Vision",
    title: "Vehicle Classification — ResNet50 & Transfer Learning",
    status: "Open Project",
    statusClass: "badge--amber",
    source: "F:\\projects\\CVV\\code1.ipynb (+ Untitled0.ipynb, project 01.ipynb)",
    metric: "5 architectures · 224×224×3 · 50 epochs",
    summary:
      "End-to-end vehicle image classification pipeline built with frozen ImageNet ResNet50 and dynamic softmax classification head. Expanded in companion notebooks with VGG16 partial fine-tuning, AlexNet-style CNN, 3-layer CNN from scratch, and MLP baseline.",
    metrics: [
      { val: "224²×3", lbl: "Input Shape" },
      { val: "50", lbl: "Configured Epochs" },
      { val: "5", lbl: "Architectures Compared" }
    ],
    highlights: [
      "Reuses pretrained ImageNet ResNet50 convolutional features with frozen layers and Flatten → Dense(softmax) head.",
      "Includes real-time ImageDataGenerator augmentation (rescale, shear 0.2, zoom 0.2, horizontal flip).",
      "Companion VGG16 notebook freezes first 17 layers with Dense(512) + Dropout(0.5) on 2 vehicle classes.",
      "Honest status: pipeline awaits TensorFlow environment installation and full Datasets/train & Datasets/test folders (only Datasets/Datasets/Test/audi present locally)."
    ],
    tags: ["TensorFlow", "Keras", "ResNet50", "VGG16", "AlexNet", "Transfer Learning"],
    code: `resnet = ResNet50(input_shape=[224, 224, 3],\n                  weights='imagenet', include_top=False)\nfor layer in resnet.layers:\n    layer.trainable = False\nx = Flatten()(resnet.output)\nprediction = Dense(len(folders), activation='softmax')(x)\nmodel = Model(inputs=resnet.input, outputs=prediction)`
  },
  {
    id: "cv3-cnn",
    domain: "cv",
    category: "Computer Vision",
    title: "Cars vs. Roads CNN & Training Diagnostics",
    status: "Verified 97.5%",
    statusClass: "badge--emerald",
    source: "F:\\projects\\Colab Notebooks\\Copy of ComputerVision3.ipynb",
    metric: "97.5% test accuracy (21 epochs)",
    summary:
      "Binary computer vision classification system distinguishing cars from roads using Keras CNNs, complete with 21-epoch convergence logs, validation curve plotting, and Cats vs. Dogs (2,000 train / 1,000 val) extension.",
    metrics: [
      { val: "97.5%", lbl: "Best Test Accuracy" },
      { val: "96.35%", lbl: "Peak Val Accuracy" },
      { val: "0.105", lbl: "Lowest Val Loss" }
    ],
    highlights: [
      "Progressed across documented runs: 87.5% (2 epochs) → 94.6% (5 epochs) → 97.5% (21 epochs).",
      "Tracks training vs. validation accuracy and loss curves to diagnose overfitting spikes (e.g., epoch 17 & 20).",
      "Loads cats_and_dogs_filtered (2,000 train / 1,000 val images) for AlexNet → VGGNet architecture exploration."
    ],
    tags: ["Keras", "CNN", "TensorFlow", "Matplotlib", "OpenCV", "Scikit-learn"],
    code: `# Epoch 21/21 (Copy of ComputerVision3.ipynb)\n# loss: 0.1075 - accuracy: 0.9688\n# val_loss: 0.1052 - val_accuracy: 0.9635\ntest_score = model.evaluate(X_test, y_test)\n# -> 0.975 (97.5% test accuracy)`
  },
  {
    id: "llm-suite",
    domain: "nlp",
    category: "NLP & LLMs",
    title: "LLM & HuggingFace Transformer Suite",
    status: "Verified Outputs",
    statusClass: "badge--violet",
    source: "F:\\projects\\Colab Notebooks\\Copy of LLM_Applications.ipynb",
    metric: "OpenAI API + 5 HuggingFace pipelines",
    summary:
      "Multi-task Generative AI and NLP workbench combining OpenAI GPT-3.5/DALL·E 3/GPT-4 Vision wrappers with local HuggingFace transformer pipelines for sentiment, NER, extractive QA, summarization, and text generation.",
    metrics: [
      { val: "91.3%", lbl: "SST-2 Sentiment Conf." },
      { val: "99.7%", lbl: "NER Top Entity Conf." },
      { val: "98.3%", lbl: "SQuAD QA Score" }
    ],
    highlights: [
      "Implements reusable OpenAI helpers: chat(), debug(code), translate_text(), image() via DALL·E 3, and vision().",
      "Runs 5 HuggingFace pipelines: DistilBERT SST-2, BERT-large CoNLL-03 NER, DistilBERT SQuAD QA, DistilBART summarization, and text generation.",
      "Security note: portfolio omits all API keys; use environment variables instead of hardcoded credentials."
    ],
    tags: ["OpenAI API", "Transformers", "DistilBERT", "BERT-NER", "DistilBART", "Pandas"],
    code: `ner_tagger = pipeline(\n  "ner",\n  aggregation_strategy="simple",\n  model="dbmdz/bert-large-cased-finetuned-conll03-english"\n)\nreader = pipeline(\n  "question-answering",\n  model="distilbert-base-cased-distilled-squad"\n)`
  },
  {
    id: "yelp-sentiment",
    domain: "nlp",
    category: "NLP & LLMs",
    title: "Yelp Review Sentiment Classifier",
    status: "Complete Pipeline",
    statusClass: "badge--cyan",
    source: "F:\\projects\\Colab Notebooks\\Copy of Sentiment_Analysis.ipynb",
    metric: "yelp_final.csv · BoW (800 features) · LogReg",
    summary:
      "Full supervised NLP workflow classifying restaurant reviews as positive or negative, from raw text cleaning and word-cloud EDA through CountVectorizer Bag-of-Words, spaCy embeddings, and Logistic Regression evaluation.",
    metrics: [
      { val: "743 KB", lbl: "Yelp Dataset" },
      { val: "800", lbl: "Max BoW Features" },
      { val: "LogReg", lbl: "Baseline Model" }
    ],
    highlights: [
      "Builds custom tokenizer with stopword filtering, punctuation stripping, and frequency word clouds.",
      "Vectorizes reviews with CountVectorizer(max_features=800) and explores en_core_web_md word embeddings.",
      "Trains and evaluates a LogisticRegression classifier with accuracy_score and interactive custom review testing."
    ],
    tags: ["NLP", "Scikit-learn", "spaCy", "NLTK", "WordCloud", "LogisticRegression"],
    code: `bow_transformer = CountVectorizer(\n  analyzer=tokenize,\n  max_features=800\n).fit(X_text)\nlogistic_model = LogisticRegression()\ny_pred = logistic_model.predict(X_test)\naccuracy = accuracy_score(y_test, y_pred)`
  },
  {
    id: "cv-kernels",
    domain: "cv",
    category: "Computer Vision",
    title: "Image Representation & Convolution Kernels Lab",
    status: "Lab Complete",
    statusClass: "badge--cyan",
    source: "Copy of ComputerVision1.ipynb & ComputerVision2.ipynb",
    metric: "Oxford-IIIT Pet Dataset · 37 breeds",
    summary:
      "Low-level Computer Vision fundamentals on the Oxford-IIIT Pet Dataset: pixel tensor manipulation, cropping & background edits, lossless Run-Length Encoding (RLE), alternate color spaces, and custom 2D convolution filters.",
    metrics: [
      { val: "37", lbl: "Animal Breeds" },
      { val: "2D", lbl: "Conv Kernels" },
      { val: "RLE", lbl: "Lossless Encoding" }
    ],
    highlights: [
      "Loads structured annotation metadata into Pandas DataFrames linked directly to pet image tensors.",
      "Implements array slicing for ROI cropping, background removal exercises, and color-space transformations.",
      "Applies custom convolution kernels to demonstrate edge detection and spatial image filtering before CNNs."
    ],
    tags: ["OpenCV", "NumPy", "PIL", "Convolution", "RLE Compression", "Seaborn"],
    code: `df = pd.read_csv(\n  "injaz/data/annotations/list.txt",\n  delimiter=" ", skiprows=6, header=None,\n  names=["stem", "class_id", "species", "breed"]\n)`
  },
  {
    id: "dav3-stats",
    domain: "ds",
    category: "Data Science & ML",
    title: "Statistical Modeling, Regression & Time-Series",
    status: "Verified R² 0.958",
    statusClass: "badge--emerald",
    source: "F:\\projects\\Colab Notebooks\\Copy of DAV_3  Basic Data Analysis Techniques.ipynb",
    metric: "R² = 0.9583 · Time-series & Fourier",
    summary:
      "Data modeling and forecasting notebook covering Pandas groupby/pivot analytics, linear & logistic regression interpretation, and time-series decomposition using trend, seasonality indicators, and Fourier features.",
    metrics: [
      { val: "0.958", lbl: "R² Score" },
      { val: "Fourier", lbl: "Seasonality Features" },
      { val: "statsmodels", lbl: "Inference Engine" }
    ],
    highlights: [
      "Achieved a verified R-squared score of 0.9583 in the regression evaluation cell.",
      "Interprets logistic regression coefficients alongside visual residual and distribution diagnostics.",
      "Builds forecasting features for trend, seasonal indicators, and Fourier harmonic components."
    ],
    tags: ["Pandas", "Scikit-learn", "Statsmodels", "Time-Series", "Seaborn", "Regression"],
    code: `# Verified output from DAV_3 notebook (Cell 31):\n# R-squared score: 0.958272869425565`
  },
  {
    id: "dav5-unsup",
    domain: "ds",
    category: "Data Science & ML",
    title: "Unsupervised Learning, PCA & Bio Clustering",
    status: "In Progress",
    statusClass: "badge--amber",
    source: "Copy of DAV_4 & DAV_5 End of DAV + Mini-Projects.ipynb",
    metric: "K-Means · PCA · 5,000-gene RNA-seq setup",
    summary:
      "Explores unsupervised structure discovery using K-Means with Elbow Method (WCSS inertia) and Principal Component Analysis (PCA) with StandardScaler across synthetic data, Iris, Breast Cancer, and an RNA-seq biology mini-project.",
    metrics: [
      { val: "150", lbl: "Iris Samples" },
      { val: "30", lbl: "Breast Cancer Feats" },
      { val: "1k × 5k", lbl: "RNA-seq Matrix Spec" }
    ],
    highlights: [
      "Implements K-Means clustering on synthetic Gaussians and Iris with Elbow Method WCSS optimization.",
      "Standardizes features with StandardScaler before projecting high-dimensional Breast Cancer data via PCA.",
      "Structures a Computational Biology mini-project workflow for 1,000 RNA-seq samples across 5,000 genes."
    ],
    tags: ["K-Means", "PCA", "StandardScaler", "Scikit-learn", "Bioinformatics", "NumPy"],
    code: `from sklearn.datasets import load_breast_cancer\ncancer = load_breast_cancer()\ncancer_df = pd.DataFrame(\n  cancer.data, columns=cancer.feature_names\n)\n# Apply StandardScaler -> PCA -> Elbow curve`
  },
  {
    id: "cloud-insider",
    domain: "cloud",
    category: "Cloud Security",
    title: "Cloud Insider Threat Case Visualization",
    status: "Verified Script",
    statusClass: "badge--emerald",
    source: "F:\\projects\\cloud\\Visualization of Insider Threat Cases.py",
    metric: "4 threat classes · 100 cases · 2 charts",
    summary:
      "Focused Python security analytics script categorizing cloud insider threat incidents across Data Theft (40%), Sabotage (25%), Unauthorized Access (20%), and Privilege Misuse (15%), outputting bar and pie visualizations.",
    metrics: [
      { val: "40%", lbl: "Data Theft" },
      { val: "25%", lbl: "Sabotage" },
      { val: "100", lbl: "Total Cases" }
    ],
    highlights: [
      "Clean, reproducible Matplotlib script exporting both bar_chart.png and pie_chart.png.",
      "Highlights Data Theft as the dominant insider threat category at 40% of recorded cases.",
      "Paired with cloud virtualization and storage fundamentals in the F:\\projects\\cloud folder."
    ],
    tags: ["Python", "Matplotlib", "Cloud Security", "Threat Analytics", "Visualization"],
    code: `threat_types = [\n  "Data Theft", "Sabotage",\n  "Privilege Misuse", "Unauthorized Access"\n]\nfrequencies = [40, 25, 15, 20]\nplt.bar(threat_types, frequencies, color='skyblue')\nplt.savefig('bar_chart.png')`
  }
];

/* =========================================================
   INIT & HELPERS
   ========================================================= */
document.addEventListener("DOMContentLoaded", () => {
  applyConfig();
  initMobileNav();
  initNeuralCanvas();
  animateCounters();
  initTrainingChart();
  initPipelineExplorer();
  initNlpInspector();
  initThreatViz();
  initProjectsGrid();
  initModal();
  initContact();
});

function applyConfig() {
  document.getElementById("brand-name").innerHTML = PORTFOLIO_CONFIG.brandHTML;
  document.getElementById("footer-name").textContent = PORTFOLIO_CONFIG.footerName;
  document.getElementById("hero-role").textContent = PORTFOLIO_CONFIG.role;
  document.getElementById("hero-summary").textContent = PORTFOLIO_CONFIG.summary;
  document.getElementById("github-link").href = PORTFOLIO_CONFIG.githubUrl;
  document.getElementById("year").textContent = new Date().getFullYear();
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    el.hidden = true;
  }, 2400);
}

/* Mobile menu */
function initMobileNav() {
  const toggle = document.getElementById("nav-toggle");
  const links = document.getElementById("nav-links");
  toggle.addEventListener("click", () => {
    const open = links.classList.toggle("is-open");
    toggle.setAttribute("aria-expanded", String(open));
  });
  links.querySelectorAll("a").forEach((a) =>
    a.addEventListener("click", () => {
      links.classList.remove("is-open");
      toggle.setAttribute("aria-expanded", "false");
    })
  );
}

/* Animated KPI counters */
function animateCounters() {
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.querySelectorAll("[data-count]").forEach((el) => {
    const target = parseFloat(el.dataset.count);
    const decimals = parseInt(el.dataset.decimals || (String(target).includes(".") ? "1" : "0"), 10);
    const suffix = el.dataset.suffix || "";
    if (reduced) {
      el.textContent = target.toFixed(decimals) + suffix;
      return;
    }
    const start = performance.now();
    const duration = 950;
    function tick(now) {
      const p = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = (target * eased).toFixed(decimals) + suffix;
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  });
}

/* Subtle Neural Network Background Canvas */
function initNeuralCanvas() {
  const canvas = document.getElementById("neural-canvas");
  if (!canvas || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const ctx = canvas.getContext("2d");
  let w = 0;
  let h = 0;
  let nodes = [];

  function resize() {
    w = canvas.width = canvas.offsetWidth;
    h = canvas.height = canvas.offsetHeight;
    const count = Math.min(46, Math.max(20, Math.floor(w / 28)));
    nodes = Array.from({ length: count }, () => ({
      x: Math.random() * w,
      y: Math.random() * h,
      vx: (Math.random() - 0.5) * 0.35,
      vy: (Math.random() - 0.5) * 0.35,
      r: Math.random() * 1.8 + 1.1,
      c: Math.random() > 0.35 ? "0,240,255" : "168,85,247"
    }));
  }

  function frame() {
    ctx.clearRect(0, 0, w, h);
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      a.x += a.vx;
      a.y += a.vy;
      if (a.x < 0 || a.x > w) a.vx *= -1;
      if (a.y < 0 || a.y > h) a.vy *= -1;

      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const dist = Math.hypot(dx, dy);
        if (dist < 135) {
          ctx.strokeStyle = `rgba(0, 240, 255, ${(1 - dist / 135) * 0.16})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }

      ctx.fillStyle = `rgba(${a.c}, 0.72)`;
      ctx.beginPath();
      ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
      ctx.fill();
    }
    requestAnimationFrame(frame);
  }

  resize();
  window.addEventListener("resize", resize);
  frame();
}

/* Interactive 21-Epoch SVG Chart */
function initTrainingChart() {
  const svg = document.getElementById("training-chart");
  const tooltip = document.getElementById("chart-tooltip");
  let activeMetric = "accuracy";

  const pad = { top: 24, right: 24, bottom: 38, left: 52 };
  const W = 680;
  const H = 300;
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  function render(metric) {
    const isAcc = metric === "accuracy";
    const yMin = isAcc ? 0.6 : 0.0;
    const yMax = isAcc ? 1.0 : 0.66;
    const xPos = (ep) => pad.left + ((ep - 1) / (CV3_HISTORY.length - 1)) * plotW;
    const yPos = (val) => pad.top + (1 - (val - yMin) / (yMax - yMin)) * plotH;

    const trainVals = CV3_HISTORY.map((d) => (isAcc ? d.acc : d.loss));
    const valVals = CV3_HISTORY.map((d) => (isAcc ? d.valAcc : d.valLoss));

    const trainPath = CV3_HISTORY.map((d, i) => `${i === 0 ? "M" : "L"} ${xPos(d.epoch).toFixed(1)} ${yPos(trainVals[i]).toFixed(1)}`).join(" ");
    const valPath = CV3_HISTORY.map((d, i) => `${i === 0 ? "M" : "L"} ${xPos(d.epoch).toFixed(1)} ${yPos(valVals[i]).toFixed(1)}`).join(" ");
    const areaPath = `${trainPath} L ${xPos(21).toFixed(1)} ${(pad.top + plotH).toFixed(1)} L ${xPos(1).toFixed(1)} ${(pad.top + plotH).toFixed(1)} Z`;

    const yTicks = isAcc ? [0.6, 0.7, 0.8, 0.9, 1.0] : [0, 0.15, 0.3, 0.45, 0.6];
    const xTicks = [1, 5, 9, 13, 17, 21];

    svg.innerHTML = `
      <defs>
        <linearGradient id="trainArea" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#00f0ff" stop-opacity="0.22" />
          <stop offset="100%" stop-color="#00f0ff" stop-opacity="0" />
        </linearGradient>
      </defs>
      ${yTicks
        .map(
          (t) => `
        <line x1="${pad.left}" y1="${yPos(t)}" x2="${W - pad.right}" y2="${yPos(t)}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="4 4" />
        <text x="${pad.left - 10}" y="${yPos(t) + 4}" text-anchor="end" fill="#6c7f9c" font-family="JetBrains Mono, monospace" font-size="11">${isAcc ? Math.round(t * 100) + "%" : t.toFixed(2)}</text>
      `
        )
        .join("")}
      ${xTicks
        .map(
          (ep) => `
        <text x="${xPos(ep)}" y="${H - 12}" text-anchor="middle" fill="#6c7f9c" font-family="JetBrains Mono, monospace" font-size="11">E${ep}</text>
      `
        )
        .join("")}
      <path d="${areaPath}" fill="url(#trainArea)" />
      <path d="${trainPath}" fill="none" stroke="#00f0ff" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" />
      <path d="${valPath}" fill="none" stroke="#ff2e88" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="5 3" />
      <line id="hover-line" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + plotH}" stroke="rgba(0,240,255,0.4)" stroke-width="1" opacity="0" />
      <circle id="dot-train" r="5" fill="#00f0ff" stroke="#05070c" stroke-width="2" opacity="0" />
      <circle id="dot-val" r="5" fill="#ff2e88" stroke="#05070c" stroke-width="2" opacity="0" />
      <rect id="chart-hit" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair" />
    `;

    const hit = svg.querySelector("#chart-hit");
    const hoverLine = svg.querySelector("#hover-line");
    const dotTrain = svg.querySelector("#dot-train");
    const dotVal = svg.querySelector("#dot-val");

    hit.addEventListener("mousemove", (e) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((e.clientX - rect.left) / rect.width) * W;
      const ratio = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
      const idx = Math.round(ratio * (CV3_HISTORY.length - 1));
      const d = CV3_HISTORY[idx];
      const cx = xPos(d.epoch);
      const tVal = isAcc ? d.acc : d.loss;
      const vVal = isAcc ? d.valAcc : d.valLoss;

      hoverLine.setAttribute("x1", cx);
      hoverLine.setAttribute("x2", cx);
      hoverLine.setAttribute("opacity", "1");
      dotTrain.setAttribute("cx", cx);
      dotTrain.setAttribute("cy", yPos(tVal));
      dotTrain.setAttribute("opacity", "1");
      dotVal.setAttribute("cx", cx);
      dotVal.setAttribute("cy", yPos(vVal));
      dotVal.setAttribute("opacity", "1");

      tooltip.hidden = false;
      tooltip.innerHTML = `
        <div style="color:#eef4ff;font-weight:700;margin-bottom:4px;">Epoch ${d.epoch} / 21</div>
        <div style="color:#00f0ff;">Train: ${isAcc ? (tVal * 100).toFixed(2) + "%" : tVal.toFixed(4)}</div>
        <div style="color:#ff7ab5;">Val:&nbsp;&nbsp; ${isAcc ? (vVal * 100).toFixed(2) + "%" : vVal.toFixed(4)}</div>
      `;
      const leftPx = (cx / W) * rect.width;
      const flip = leftPx > rect.width * 0.65;
      tooltip.style.left = flip ? `${leftPx - 160}px` : `${leftPx + 14}px`;
      tooltip.style.top = "18px";
    });

    hit.addEventListener("mouseleave", () => {
      hoverLine.setAttribute("opacity", "0");
      dotTrain.setAttribute("opacity", "0");
      dotVal.setAttribute("opacity", "0");
      tooltip.hidden = true;
    });
  }

  document.querySelectorAll("[data-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-metric]").forEach((b) => {
        b.classList.remove("is-active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("is-active");
      btn.setAttribute("aria-selected", "true");
      activeMetric = btn.dataset.metric;
      render(activeMetric);
    });
  });

  render(activeMetric);
}

/* Interactive Architecture Pipeline */
function initPipelineExplorer() {
  const flowEl = document.getElementById("pipeline-flow");
  const statusEl = document.getElementById("arch-status");
  const stageEl = document.getElementById("inspector-stage");
  const titleEl = document.getElementById("inspector-title");
  const descEl = document.getElementById("inspector-desc");
  const codeEl = document.getElementById("inspector-code");

  function selectStage(archKey, idx) {
    const s = ARCHITECTURES[archKey].stages[idx];
    flowEl.querySelectorAll(".stage-node").forEach((n, i) => n.classList.toggle("is-active", i === idx));
    stageEl.textContent = s.stage;
    titleEl.textContent = s.name;
    descEl.textContent = s.desc;
    codeEl.textContent = s.code;
  }

  function loadArch(archKey) {
    const arch = ARCHITECTURES[archKey];
    statusEl.textContent = arch.status;
    statusEl.className = `badge ${arch.badgeClass}`;

    flowEl.innerHTML = arch.stages
      .map(
        (s, idx) => `
      <button type="button" class="stage-node ${idx === 0 ? "is-active" : ""}" data-stage-idx="${idx}">
        <div class="stage-node__index">${s.stage}</div>
        <div class="stage-node__name">${s.name}</div>
        <div class="stage-node__shape">${s.shape}</div>
      </button>
    `
      )
      .join("");

    flowEl.querySelectorAll(".stage-node").forEach((btn) =>
      btn.addEventListener("click", () => selectStage(archKey, parseInt(btn.dataset.stageIdx, 10)))
    );

    selectStage(archKey, 0);
  }

  document.querySelectorAll("[data-arch]").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll("[data-arch]").forEach((t) => {
        t.classList.remove("is-active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("is-active");
      tab.setAttribute("aria-selected", "true");
      loadArch(tab.dataset.arch);
    });
  });

  loadArch("resnet50");
}

/* Interactive HuggingFace NLP Inspector */
function initNlpInspector() {
  const body = document.getElementById("nlp-body");

  function render(taskKey) {
    const t = NLP_TASKS[taskKey];
    body.innerHTML = `
      <div class="nlp-meta">
        <span>pipeline("${t.task}")</span>
        <span class="accent-cyan">${t.model}</span>
      </div>
      <div class="nlp-sample">${t.sample}</div>
      ${t.render()}
    `;
  }

  document.querySelectorAll("[data-task]").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll("[data-task]").forEach((t) => {
        t.classList.remove("is-active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("is-active");
      tab.setAttribute("aria-selected", "true");
      render(tab.dataset.task);
    });
  });

  render("sentiment");
}

/* Interactive Cloud Insider Threat Chart */
function initThreatViz() {
  const host = document.getElementById("threat-viz");

  function renderBar() {
    host.innerHTML = `
      <div class="threat-bars">
        ${THREAT_DATA.map(
          (item) => `
          <div>
            <div class="threat-bar__head">
              <span>${item.label}</span>
              <span style="font-family:var(--font-mono);color:${item.color};font-weight:700;">${item.count}%</span>
            </div>
            <div class="threat-bar__track">
              <div class="threat-bar__fill" style="width:${item.count}%;background:${item.color};box-shadow:0 0 12px ${item.color}66;"></div>
            </div>
          </div>
        `
        ).join("")}
      </div>
    `;
  }

  function renderDonut() {
    const r = 64;
    const circ = 2 * Math.PI * r;
    let offset = 0;
    const segs = THREAT_DATA.map((item) => {
      const len = (item.count / 100) * circ;
      const seg = `<circle cx="90" cy="90" r="${r}" fill="none" stroke="${item.color}" stroke-width="22" stroke-dasharray="${len.toFixed(2)} ${circ.toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 90 90)" />`;
      offset += len;
      return seg;
    }).join("");

    host.innerHTML = `
      <div class="donut-wrap">
        <svg width="180" height="180" viewBox="0 0 180 180" role="img" aria-label="Insider threat distribution donut chart">
          ${segs}
          <text x="90" y="86" text-anchor="middle" fill="#eef4ff" font-family="JetBrains Mono, monospace" font-size="22" font-weight="700">100</text>
          <text x="90" y="106" text-anchor="middle" fill="#6c7f9c" font-family="JetBrains Mono, monospace" font-size="10">CASES</text>
        </svg>
        <div class="donut-legend">
          ${THREAT_DATA.map(
            (i) => `
            <div class="donut-legend__row">
              <span class="donut-dot" style="background:${i.color};box-shadow:0 0 8px ${i.color}88;"></span>
              <span>${i.label}</span>
              <span class="mono-dim" style="margin-left:auto;">${i.count}%</span>
            </div>
          `
          ).join("")}
        </div>
      </div>
    `;
  }

  document.querySelectorAll("[data-threat-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-threat-view]").forEach((b) => {
        b.classList.remove("is-active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("is-active");
      btn.setAttribute("aria-selected", "true");
      if (btn.dataset.threatView === "bar") renderBar();
      else renderDonut();
    });
  });

  renderBar();
}

/* Projects Archive Grid & Filtering */
function initProjectsGrid() {
  const grid = document.getElementById("projects-grid");

  function render(filter) {
    const list = filter === "all" ? PROJECTS : PROJECTS.filter((p) => p.domain === filter);
    grid.innerHTML = list
      .map(
        (p) => `
      <article class="hud-card project-card" tabindex="0" role="button" data-project-id="${p.id}" aria-label="Open details for ${p.title}">
        <div class="project-card__top">
          <span class="mono-label">${p.category}</span>
          <span class="badge ${p.statusClass}">${p.status}</span>
        </div>
        <h3 class="project-card__title">${p.title}</h3>
        <p class="project-card__desc">${p.summary}</p>
        <div class="project-card__metric">${p.metric}</div>
        <div class="project-card__foot">
          <span>${p.tags.slice(0, 3).join(" · ")}</span>
          <span class="project-card__open">INSPECT &rarr;</span>
        </div>
      </article>
    `
      )
      .join("");

    grid.querySelectorAll(".project-card").forEach((card) => {
      const open = () => openModal(card.dataset.projectId);
      card.addEventListener("click", open);
      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      });
    });
  }

  document.querySelectorAll("[data-filter]").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll("[data-filter]").forEach((b) => b.classList.remove("is-active"));
      pill.classList.add("is-active");
      render(pill.dataset.filter);
    });
  });

  render("all");
}

/* Project Detail Modal */
let openModal;
function initModal() {
  const modal = document.getElementById("project-modal");
  const closeEls = modal.querySelectorAll("[data-close-modal]");

  openModal = function (id) {
    const p = PROJECTS.find((item) => item.id === id);
    if (!p) return;

    document.getElementById("modal-category").textContent = p.category;
    const st = document.getElementById("modal-status");
    st.textContent = p.status;
    st.className = `badge ${p.statusClass}`;
    document.getElementById("modal-title").textContent = p.title;
    document.getElementById("modal-source").textContent = `SOURCE: ${p.source}`;
    document.getElementById("modal-summary").textContent = p.summary;

    document.getElementById("modal-metrics").innerHTML = p.metrics
      .map((m) => `<div class="modal-metric"><div class="modal-metric__val">${m.val}</div><div class="modal-metric__lbl">${m.lbl}</div></div>`)
      .join("");

    document.getElementById("modal-highlights").innerHTML = p.highlights.map((h) => `<li>${h}</li>`).join("");
    document.getElementById("modal-tags").innerHTML = p.tags.map((t) => `<span class="tag">${t}</span>`).join("");
    document.getElementById("modal-code").textContent = p.code;

    modal.hidden = false;
    document.body.style.overflow = "hidden";
    modal.querySelector(".modal__close").focus();
  };

  function close() {
    modal.hidden = true;
    document.body.style.overflow = "";
  }

  closeEls.forEach((el) => el.addEventListener("click", close));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !modal.hidden) close();
  });
}

/* Contact Copy Email */
function initContact() {
  const btn = document.getElementById("copy-email-btn");
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(PORTFOLIO_CONFIG.email);
      showToast(`Copied: ${PORTFOLIO_CONFIG.email}`);
    } catch {
      showToast(PORTFOLIO_CONFIG.email);
    }
  });
}
