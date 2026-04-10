---
title: Data Analyst Sandbox
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
tags:
  - openenv
---

<div align="center">
  <br />
  <h1>📊 Data Analyst Sandbox</h1>
  <h3>An immersive, production-grade OpenEnv Environment for AI Agents</h3>
  <br />
  <p>
    <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python" />
    <img src="https://img.shields.io/badge/Hugging%20Face-OpenEnv-yellow?style=for-the-badge&logo=huggingface" />
    <img src="https://img.shields.io/badge/FastAPI-Server-009688?style=for-the-badge&logo=fastapi" />
    <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker" />
  </p>
</div>

<br />

> **Data Analyst Sandbox** is a real-world *OpenEnv* environment built for the **Meta OpenEnv Hackathon**. It enables AI agents to simulate the role of a professional Data Analyst by interpreting messy datasets, generating executable Python/Pandas code, and iteratively improving solutions through structured feedback.

---

## 🌍 Impact & Significance

Data cleaning accounts for **60–80%** of a data professional’s workflow, yet remains one of the least automated processes in AI systems today.

This environment enables agents to:

* Interpret unstructured enterprise data
* Perform realistic preprocessing tasks
* Improve solutions through measurable feedback

It represents a step toward **autonomous, reliable data analysis systems**.

---

## 🧠 Key Innovations

* 🛡️ **Secure Execution Sandbox**
  Agent-generated code is executed in isolated environments with restricted system access (`os.system`, `subprocess`, etc.).

* ⚖️ **Deterministic Mathematical Grading**
  Outputs are evaluated against hidden ground truth (`gold.csv`) using strict column-level and value-level verification.

* 📈 **Continuous Reward Signals**
  Agents receive **fractional scores (0.0 → 1.0)** at every step, enabling meaningful partial progress tracking.

* 🔁 **Iterative Learning Loop**
  Agents refine their outputs based on execution feedback, mimicking real-world debugging workflows.

---

## 🏗️ System Architecture

```
Agent → Generates Code → Sandbox Execution → Grader → Score Feedback → Repeat
```

* Backend: FastAPI
* Execution: Secure Python sandbox
* Evaluation: Deterministic grading engine
* Agent: LLM-based code generation

---

## 🎯 Task Design (Easy → Medium → Hard)

### 🟢 Task 1 — Drop & Strip *(Easy)*

* Clean whitespace-polluted CRM dataset
* Remove duplicates and unwanted columns

---

### 🟡 Task 2 — Standardize & Merge *(Medium)*

* Normalize inconsistent date formats (ISO-8601)
* Merge relational datasets correctly

---

### 🔴 Task 3 — Impute & Aggregate *(Hard)*

* Reconstruct missing categorical values
* Impute numerical values using statistical methods
* Aggregate results into structured output

---

## 📊 Reward & Evaluation Design

| Component        | Description                    |
| ---------------- | ------------------------------ |
| Partial Progress | Continuous scoring (0.0 – 1.0) |
| Schema Matching  | Column validation              |
| Value Accuracy   | Exact output comparison        |
| Error Handling   | Penalizes incorrect execution  |

---

## 🧠 Action & Observation Space

### Action Space

| Field         | Type  | Description                   |
| ------------- | ----- | ----------------------------- |
| `python_code` | `str` | Executable Python/Pandas code |

### Observation Space

| Field              | Type          | Description  |
| ------------------ | ------------- | ------------ |
| `task_id`          | `int`         | Active task  |
| `task_description` | `str`         | Instructions |
| `execution_output` | `str`         | Logs         |
| `current_score`    | `float`       | Accuracy     |
| `df_preview`       | `str`         | Data preview |
| `error_message`    | `str \| None` | Errors       |

---

## ⚙️ OpenEnv Compliance

✔ Implements required APIs:

* `reset()`
* `step()`
* `state()`

✔ Includes:

* Typed models
* Structured rewards
* Multi-task evaluation
* Deterministic graders

---

## 🚀 Installation & Setup

```bash
git clone https://github.com/vary27/data-analyst-env.git
cd data-analyst-env

python -m venv .venv
.\.venv\Scripts\Activate

pip install -e .
```

---

## ▶️ Run the Environment

```bash
cd server
python -m uvicorn app:app --host 0.0.0.0 --port 7860
```

---

## 🤖 Run the Inference Agent

```bash
python inference.py
```

---

## 🔐 Environment Configuration

```
API_BASE_URL=your_api_url
MODEL_NAME=your_model_name
HF_TOKEN=your_token
```

---

## 🐳 Docker Support

```bash
docker build -t data-analyst-env .
docker run -p 7860:7860 data-analyst-env
```

---

## 📊 Baseline Performance

| Task        | Difficulty | Score    |
| ----------- | ---------- | -------- |
| Task 1      | Easy       | 0.75     |
| Task 2      | Medium     | 0.98     |
| Task 3      | Hard       | 1.00     |
| **Average** | —          | **0.91** |

---

## 🔮 Future Scope

* 📂 Custom dataset upload
* 📊 Automated dashboard generation
* 💬 Natural language querying
* 🧠 Explainable AI outputs

---

## 👥 Team MetaMinds

* Tejaswini Kulkarni — Team Lead
* Kajal Ahire — Developer
* Varun Junja — Developer

---

## 📌 Final Note

> This project demonstrates how AI agents can move beyond static predictions and actively solve complex, real-world data problems through iterative reasoning and structured feedback.
