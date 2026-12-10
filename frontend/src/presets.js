/**
 * Demo Presets for 1-Click Evaluation Presentations
 */

export const DEMO_PRESETS = [
  {
    id: "crop_disease",
    label: "🌾 Crop Disease Detection (Computer Vision)",
    title: "AI-Based Crop Disease Detection Using Deep Learning and Transfer Learning",
    application_area: "Agriculture, Smart Farming, Precision Agriculture",
    problem_statement:
      "Crop diseases cause devastating losses in agricultural yield worldwide, threatening food security. Manual visual inspection by farmers is slow, labor-intensive, error-prone, and reliant on scarce agricultural extension experts.",
    objectives:
      "1. Build an automated deep learning CNN classifier to detect 14+ crop leaf diseases.\n2. Leverage transfer learning using ResNet50 and MobileNet architectures.\n3. Achieve over 95% classification accuracy on PlantVillage benchmark.\n4. Optimize model size for real-time mobile inference by farmers.",
    methodology:
      "Data preprocessing and augmentation on 54,000 leaf images from PlantVillage. Comparative transfer learning fine-tuning with ResNet50 and MobileNet. Hyperparameter tuning using Adam optimizer and cross-entropy loss. Metric evaluation via precision, recall, and F1-score.",
    technologies:
      "Python, TensorFlow, Keras, OpenCV, MobileNet, ResNet50, Flask, React Native",
    dataset: "PlantVillage Dataset (54,306 labeled leaf images across 38 crop-disease classes)",
    expected_outcome: "Mobile-ready crop disease classifier achieving >=95% accuracy with explainable predictions.",
    keywords:
      "crop disease detection, deep learning, CNN, transfer learning, image classification, agriculture, plant pathology",
  },
  {
    id: "blockchain_ehr",
    label: "🏥 Decentralized Healthcare EHR (Blockchain & IPFS)",
    title: "Decentralized Electronic Health Record Management Using Consortium Blockchain and IPFS",
    application_area: "Healthcare Informatics, Cyber Security, Distributed Systems",
    problem_statement:
      "Centralized Electronic Health Record (EHR) databases suffer from single points of failure, vulnerable data silos, lack of patient-controlled data sharing, and frequent ransomware attacks compromising sensitive patient medical records.",
    objectives:
      "1. Design a decentralized, patient-centric EHR sharing architecture.\n2. Store high-resolution medical diagnostic images off-chain on IPFS content addressing.\n3. Implement role-based smart contracts for automated clinical consent management.\n4. Guarantee cryptographic integrity and immutable audit logs.",
    methodology:
      "Solidity smart contracts deployed on Ethereum testnet. InterPlanetary File System (IPFS) integration for decentralized storage of encrypted medical files. Asymmetric AES-256 encryption with proxy re-encryption for secure doctor-patient key exchange.",
    technologies:
      "Solidity, Ethereum, IPFS, Web3.js, Node.js, React, Cryptography, Smart Contracts",
    dataset: "Synthetic HL7 FHIR clinical records and sample DICOM medical images",
    expected_outcome: "Patient-controlled EHR portal with sub-second smart-contract consent verification and IPFS audit trail.",
    keywords:
      "blockchain, electronic health records, IPFS, smart contracts, decentralized healthcare, data privacy, patient consent",
  },
  {
    id: "sentiment_nlp",
    label: "💬 Sentiment & Misinformation Detection (NLP Transformers)",
    title: "Real-Time Sentiment Analysis and Misinformation Detection on Social Media Using Transformers",
    application_area: "Natural Language Processing, Social Media Analytics, Information Security",
    problem_statement:
      "The viral proliferation of fabricated news and malicious narratives across microblogging platforms creates panic and social instability. Traditional bag-of-words and lexical sentiment tools cannot capture contextual sarcasm or deceptive intent.",
    objectives:
      "1. Develop a multi-task NLP pipeline for sentiment polarity and truthfulness scoring.\n2. Fine-tune contextual Transformer models (BERT & RoBERTa) on streaming social media text.\n3. Achieve 90%+ classification accuracy across benchmark Twitter datasets.\n4. Provide explainable attention-weight highlighting for verified statements.",
    methodology:
      "Streaming ingestion of Twitter microtext via API. Text cleaning, emoji normalization, and subword tokenization. Fine-tuning bidirectional BERT representations with classification heads. Multi-class sentiment and stance verification against credible knowledge bases.",
    technologies:
      "Python, PyTorch, Hugging Face Transformers, BERT, RoBERTa, NLTK, FastAPI",
    dataset: "Sentiment140 & LIAR / FakeNewsNet social media benchmark datasets",
    expected_outcome: "Real-time REST API and dashboard scoring social media posts for sentiment polarity and misinformation risk.",
    keywords:
      "sentiment analysis, fake news detection, NLP, transformers, BERT, social media, text classification, opinion mining",
  },
];
