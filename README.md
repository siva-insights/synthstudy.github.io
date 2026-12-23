# SEDG — Synthetic Experimental Data Generator

SEDG helps behavioral researchers generate synthetic participant responses for experiments using local and cloud-based LLMs, so stimuli, survey items, and theoretical predictions can be piloted before costly human-subject data collection.

**Live app:** https://synthstudy.vercel.app/

**Contents:** [What SEDG does](#what-sedg-does) · [Cloud or local](#cloud-or-local-models) · [Quick start](#quick-start) · [How a run works](#how-a-run-works) · [When SEDG asks again](#when-sedg-asks-the-model-again) · [When a run stops](#when-a-run-stops-by-itself) · [The output file](#the-output-file) · [Cost](#cost) · [Privacy](#where-your-data-goes) · [Responsible use](#reproducibility-and-responsible-use) · [Common questions](#common-questions)

## What SEDG does

You describe an experiment: the conditions, the stimuli, and the questions. SEDG asks a large language model (LLM) to answer as many separate survey respondents, checks every answer, and gives you an Excel file with one row per respondent.

- **Models:** OpenAI, Google Gemini, Anthropic Claude and OpenRouter with your own API key, or local models through Ollama or another engine such as Splash, Atomic Chat or LM Studio.
- **Respondents:** published persona datasets (Twin-2K-500, NVIDIA Nemotron-Personas-USA, PersonaHub), your own Excel sheet of personas, or no persona.
- **Stimuli:** text and images. Audio and video also work with cloud models that accept them.
- **Questions:** whole-number scales, decimal scales, or open text.
- **Record keeping:** every row holds the exact prompt, the model's raw reply, the settings used, and a label saying the data is synthetic.

## Cloud or local models

| | Cloud | Local (OLSEDG) |
|---|---|---|
| Where the model runs | On the provider's servers | On your own computer, through Ollama or [another engine](#use-another-local-engine) |
| What you need | A browser and an API key | The OLSEDG Helper app, Ollama, and a downloaded model |
| Cost | The provider bills you | Free |
| Study materials | Sent to the provider | Stay on your computer |
| Files accepted | Images, audio, video (depends on the model) | Images (depends on the model) |

## Quick start

1. Open https://synthstudy.vercel.app/. There is nothing to install for cloud models.
2. **LLM Setup:** choose a cloud provider, paste your API key and pick a model. For a local model, start the OLSEDG Helper and click **Validate Setup**.
3. **Study Setup:** enter the study name, number of conditions, samples per condition, temperature, and persona source.
4. **Stimuli:** write the text for each condition. Put `{Q1}`, `{Q2}` where each question should appear, and `{Image1}`, `{Image2}` where images go.
5. **Questions:** add the question text and the scale.
6. Click **View Preview** to see exactly what each respondent will receive.
7. Click **Generate Responses**. The Excel file downloads when the run ends.

Try 2 or 3 samples per condition first and look at the file before a large run. **Download Study Info** saves the whole setup as a Word file that you can load again later.

## How a run works

1. **Assignment.** Each condition gets exactly the number of samples you asked for. Personas and conditions are assigned at random or in order, as you choose.
2. **Prompt.** For each respondent, SEDG fills the Generic Instruction with the persona, the stimuli with the questions in place, and the required answer format. You can edit the Generic Instruction.
3. **Request.** Each respondent is a separate conversation. No respondent sees another respondent's answers.
4. **Check.** SEDG reads answers in the form `Q1=3`. An answer is **valid** when every question shown has a usable answer within its scale.
5. **Save.** Every respondent gets a row, including those with an invalid answer or an error, so nothing is dropped without a trace.

## When SEDG asks the model again

Asking again is a new request, and paid models bill each one. SEDG asks again only in these cases:

| What happened | What SEDG does |
|---|---|
| An answer is missing or outside the scale, or there is no text | Asks again, up to 5 times in all |
| The same, but temperature is 0 | Asks once only, because the model would give nearly the same answer (models that ignore temperature are still asked again) |
| The same, but the answer reached the length limit (cloud) | Does not ask again, because it would most likely be cut off again |
| The provider reports a rate limit (cloud, error 429) | Waits and sends the same request again for a few rounds. The count above continues; it does not start over |
| The provider reports an error inside its reply (OpenRouter) | Asks again, up to 5 times in all |
| The model refuses the chosen reasoning level (cloud) | Sends it once more without the level |
| Any other error (cloud), such as a wrong API key | Does not ask again. The row is marked `error` |

The `retry_count` column shows how many times the model was asked, and `retry_reason` says why. After a cloud run, the screen also shows the number of extra requests.

Temperature 0 is the default. If you get many invalid answers, set a higher temperature so that SEDG can ask again, or try another model.

## When a run stops by itself

Finished responses are kept and downloaded when:

- 10 respondents in a row get no answer at all
- a cloud model refuses the input because it is too long
- the free OpenRouter requests for the day are used up
- Ollama or your other local engine reports an error during a run

Input that is too long is never shortened by SEDG. For local models, the helper measures the longest input first and does not start if it cannot fit. With Ollama, you can set the context window after **Validate Setup**.

You can also press Stop at any time. If the browser tab closes during a cloud run, SEDG offers the finished responses when you open it again in the same browser (kept for 7 days).

## The output file

The Excel file has three sheets: the responses, `manifest` (the settings of the run), and `Variable Descriptions` (what each column means). These columns tell you whether a row can be used:

| Column | What it tells you |
|---|---|
| `validation` | `valid`, `invalid` (an answer is missing or outside the scale) or `error` (no answer) |
| `invalid_questions` | Which questions have a problem |
| `retry_count`, `retry_reason` | How many times the model was asked, and why |
| `input_status`, `input_tokens` | Whether the model read the whole input, and how much it read |
| `answer_status` (cloud) | Whether the model finished its answer, or why it was cut off |
| `raw_response` | The model's reply as received, or the error message |

An answer that was cut off can still be `valid` when every question was found in it. Check `answer_status`, especially for open text questions.

If a cell is too long for Excel, a cloud run is saved as CSV instead. A CSV file has only the responses.

## Cost

SEDG is free. With cloud models you pay the provider for input and output tokens, including thinking tokens for reasoning models. SEDG shows an estimate before the run. It does not include answers that have to be asked again. **Optimize for Prompt Caching** (on by default) can lower the input cost.

## Where your data goes

- **Cloud models:** your browser sends the prompts and files directly to the provider you chose. Your API key is used only for those requests, and SEDG does not save it.
- **Local models:** prompts go only to Ollama, or the engine you chose, on your own computer. The helper refuses addresses on other computers. (Some engine apps can also offer cloud models. If you pick one of those, that app sends your prompts to its provider.)
- **Unfinished cloud runs:** finished responses are kept in your own browser for up to 7 days, then removed.
- **SEDG's own records:** page statistics and usage counts, such as the number of responses generated. They do not include study materials or responses. Comments you post under Community are public.
- **SEDG Helper (the chat on the page):** runs on your own API key or OpenRouter account. It sends your question, the settings, the error on screen, and the run log, but not your API key, study name, stimuli, questions or personas. Anything you type in the chat is sent.

## Reproducibility and responsible use

The **random seed** repeats which persona and which condition each respondent gets. It is not sent to the model, so answers can still differ between runs. To document a run, keep the Study Info file and the output file.

Synthetic responses are for piloting and pretesting. They are not a substitute for human participants in confirmatory research. Every row is marked `LLM-synthetic`.

## Common questions

**The helper is not found.** Start the OLSEDG Helper, use Chrome, Edge or Firefox, and allow the connection if the browser asks about your local network. The helper uses port 8000, or 8017 or 8027 if another program has it.

**A local model is slow.** It may be too large for your graphics memory. Try a smaller one from the recommended lightweight models.

**`(no text from the model)` in `raw_response`.** The reply was empty. Reasoning models can use all their space on thinking, so choose a lower reasoning level or another model.

**Still stuck?** Ask the SEDG Helper chat on the page, or use **Raise an issue** there.

## Install the OLSEDG Helper (local models)

1. Install [Ollama](https://ollama.com/), or [use another local engine](#use-another-local-engine).
2. Download the OLSEDG Helper for macOS or Windows from the website or from [GitHub Releases](https://github.com/siva-insights/synthstudy.github.io/releases).
3. Open it and install a model under **Install Model**.
4. Keep the helper open while you generate responses. Its **Update** button installs new versions.

Output files are saved in your Downloads folder.

### Use another local engine

Ollama is the default, but any engine on your computer with an OpenAI-style API works. Under **LLM Setup > Run the model with**, choose Splash, Atomic Chat, LM Studio, llama.cpp or another one. You still need the OLSEDG Helper, but not Ollama.

Tried with the real app so far: Ollama, Atomic Chat and llama.cpp. Splash (needs macOS 26.4 or later) and LM Studio follow their documentation but have not been tried yet, so start with a few respondents.

**Atomic Chat** only offers models that are loaded, even if its sidebar names another one. If the model menu stays empty, click **Stop**, then **Start** in its Server panel.

1. Load a model in the engine, with a context window that fits your longest input plus the answer, and start its local server.
2. Check the server address on the page, pick a model, and click **Validate Setup**.

| | Ollama | Other engines |
|---|---|---|
| Install and remove models | In the helper | In the engine |
| Context window | Set on the page for each study | Set in the engine. Before a run, the helper checks that the longest input fits and is read in full |
| Reasoning (thinking) | Set on the page | Set on the page and passed on; not every engine or model follows it. The `thinking_used` column shows what happened |
| Model details in the output file | Filled in | Often only the model name, so there is a field to type the rest |
| Respondents at once | Chosen by model size | Your choice (1 by default) |

**Splash** also uses port 8000. If the helper is already open, start Splash on another port: `splash serve --model MODEL --port 8001`.

The same model can answer differently in another engine or at another quantization, so use one engine for a whole study and report it. The output file records it in `provider` and on the `manifest` sheet.

To run the helper from source instead:

```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app
```

**macOS note:** the prebuilt app is unsigned. If macOS blocks it, remove the quarantine attribute:

```bash
xattr -dr com.apple.quarantine "OLSEDG Helper.app"
```

### Signing the Mac app (maintainers)

The build signs the Mac app and has Apple notarize it, so it opens with a normal double-click, once these repository secrets exist (**Settings > Secrets and variables > Actions**). Without them it builds the unsigned app.

| Secret | Value |
| --- | --- |
| `MACOS_CERT_P12` | A **Developer ID Application** certificate with its private key, exported from Keychain Access as a `.p12` file, in base64 (`base64 -i cert.p12`) |
| `MACOS_CERT_PASSWORD` | The password chosen when exporting the `.p12` file |
| `APPLE_ID` | The Apple Account email of a member of the developer team |
| `APPLE_APP_PASSWORD` | An app-specific password for that account, from [account.apple.com](https://account.apple.com/) |
| `APPLE_TEAM_ID` | The 10-character Team ID of the Apple Developer membership |

This needs an [Apple Developer Program](https://developer.apple.com/programs/) membership. After adding the secrets, run **Actions > Build OLSEDG Helper > Run workflow** on `main`. If Apple rejects the app, the build stops and the current download stays as it is.

## More documentation

This page describes the current version. The two Word files below are from July 2026, so some details in them are older:

- [SEDG_User_Guide.docx](SEDG_User_Guide.docx)
- [SEDG_Parameters.docx](SEDG_Parameters.docx)

## Tests

```bash
cd backend
pytest
```

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT — see [LICENSE.txt](LICENSE.txt).

## Authors

- Siva Shanmugam Mariappan ([ORCID 0000-0001-8200-3579](https://orcid.org/0000-0001-8200-3579)) — The University of Texas at San Antonio
- Ashwin Malshe ([ORCID 0000-0002-3429-4268](https://orcid.org/0000-0002-3429-4268)) — The University of Texas at San Antonio
