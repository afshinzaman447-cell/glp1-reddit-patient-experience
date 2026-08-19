# glp1-reddit-patient-experience
LLM-based extraction of patient-reported side effects and switching behaviour from Reddit GLP-1 communities.

## Project Overview
This repository contains the data extraction and analysis pipeline for the MSc AI in the Biosciences dissertation. 

The project is split into two main pipelines:
1. **Patient Record Builder (`Scrapper.2.py`)**: Processes bulk Reddit JSONL data from three subreddits (r/liraglutide, r/mounjaro, r/trulicity) to construct pseudonymised, longitudinal datasets of patient-reported experiences.
2. **GPT Analysis Pipeline (`analyser.py`)**: A three-stage extraction pipeline utilising OpenAI's `gpt-4.1-mini` model to extract side-effect signals, completed medication switches, and verify causal narratives linking side effects to switching decisions.

## Environment Setup & Prerequisites

*   **Python Version:** Python 3.9+ (Tested on 3.11)
*   **Dependencies:** Install required libraries using `pip`:
    ```bash
    pip install pandas tqdm zstandard openai matplotlib seaborn plotly
    ```
    *(Note: `zstandard` is only required if reading compressed `.zst` files directly).*

## Execution Pipeline

### Step 1: Set Environment Variables
To adhere to ethical data handling guidelines, usernames are cryptographically hashed using SHA-256. You must set a local environment variable with a secret salt before running the script. You also need an OpenAI API key for the extraction phase.

```bash
export GLP1_HASH_SALT="your-long-random-secret-phrase-here"
export OPENAI_API_KEY="your-openai-api-key"## Execution Pipeline

### Step 1: Set Environment Variables
To adhere to ethical data handling guidelines, usernames are cryptographically hashed using SHA-256. You must set a local environment variable with a secret salt before running the script. You also need an OpenAI API key for the extraction phase.

```bash
export GLP1_HASH_SALT="your-long-random-secret-phrase-here"
export OPENAI_API_KEY="your-openai-api-key"
```

```bash
python Scrapper.2.py --output-dir glp1_patient_build --require-obesity-signal
```

```bash
python analyser.py --input-file glp1_patient_build/glp1_reddit_patients.csv --output-dir glp1_side_effect_switching_analysis
```
