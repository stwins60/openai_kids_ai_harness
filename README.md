# OpenAI Kids AI Harness

A beginner-friendly Python project for children ages 7–10, with adult
supervision.

## What it teaches

- How a Python program calls an AI model
- How test cases work
- How to check answers with simple rules
- Why private information should not be shared
- How moderation adds a safety layer
- Why an AI may sometimes produce different answers

## 1. Install Python and the OpenAI package

```bash
python -m pip install -r requirements.txt
```

## 2. Set the API key

Do not paste the API key into the Python file.

### Windows PowerShell

```powershell
$env:OPENAI_API_KEY="your-api-key"
```

### macOS or Linux

```bash
export OPENAI_API_KEY="your-api-key"
```

## 3. Run the harness

```bash
python kid_openai_ai_harness.py --test
```

Each test makes an API request and may incur a small API charge.

## 4. Open the playground

```bash
python kid_openai_ai_harness.py --play
```

## 5. Ask one question

```bash
python kid_openai_ai_harness.py --question "Why is the sky blue?"
```

## Adult supervision

The program includes local privacy checks and OpenAI moderation, but these are
supporting controls rather than a replacement for adult supervision. Children
should not enter their real name, address, school, phone number, passwords, or
account details.
