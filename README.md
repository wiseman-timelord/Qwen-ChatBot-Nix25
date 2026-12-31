# Qwen-ChatBot-Nix25
Status: Beta (Recently converted from the v0.43 windows version)

### Description...
A high-quality local chat interface for Qwen GGUF models on Nix25, using Python ~3.12. An optimal number of features for a ChatBot, as well as, dynamic buttons/panels on the interface and websearch and RAG and TTS and archiving of sessions, and all on local models, so no imposed, limitations or guidelines (model dependent). This tool provides a comparable interface to premium non-agentic AI services, where the configuration is intended to be intelligent, without over-complication. The program uses offline libraries (apart from websearch) instead of, online services or repeat download or registration. This program is a continuation of my go-to local light-AI (for lighter ai tasks), I have focused the program towards Llama.cpp on Nix25 with GGUF and Vulkan. 

### Media
- Here is the Interactions page, a Portrait display with Qwen3.8-9B-Abliterated-25-GGUF, demonstrating the improved websearch (v0.43 on Windows)... 
![Media_Missing](https://github.com/wiseman-timelord/Qwen-Windows-Gguf/blob/main/Media/Interactions_Page.jpg)

- Here is the LlmLibrary page, the models are all alpha-numeric order on the new interface (v0.40 on Windows)... 
![Media_Missing](https://github.com/wiseman-timelord/Qwen-Windows-Gguf/blob/main/Media/LlmLibrary_Page.jpg)

- Here is the Configuration page, you can see there are many options here, but not too many (v0.26 on Windows)... 
![Media_Missing](https://github.com/wiseman-timelord/Qwen-Windows-Gguf/blob/main/Media/Configuration_Page.jpg)

- Here is the Preferences page, the Output Filter is now a good one, the filters are experimental and customizable (v0.27 on Windows)... 
![Media_Missing](https://github.com/wiseman-timelord/Qwen-Windows-Gguf/blob/main/Media/Preferences_Page.jpg)

### Features
- **Qt-Web Custom Browser**: The interface uses Qt6 WebEngine with Gradio, appearing as a regular application; your default browser is untouched.
- **GPU Support**: Vulkan (binary download or compile), with GPU selection for multi CPU/GPU setups; CPU-only mode also supported.
- **Research-Grade Tools**: RAG, web search, chunking, THINK-phase streaming, Markdown formatting, and file attachments.
- **Text To Speech**: Kokoro TTS for realistic reading of output, filtered of symbols/tags/thinking appropriately.
- **Speech To Text**: Whisper_Faster for fast STT, which work great now with the Assess Microphone Volume button in configuration page, for optimizing levels.
- **Models Library**: Sets Library folder, then program search the folder/subfolders in location for "Ggufs" but not "mmproj", and list.
- **Common File Support**: Handles `.bat`, `.py`, `.ps1`, `.txt`, `.json`, `.yaml`, `.psd1`, `.xaml`, and other common formats.
- **Configurable Context**: Set model context to 8192-138072, and batch output to 256-8192.
- **Enhanced Interface Controls**: Load/unload models, manage sessions, shutdown, and configure settings.
- **Highly Customizable UI**: 4-16 session history slots, 2-10 file slots, session log 450-1300px height, 2-8 lines of input.
- **Collapsable Left/Right Columns**: Like modern AI interfaces, with concise collapsed view for commonly used buttons.
- **Asynchronous Response Stream**: Separate thread with its own event loop, so response chunks are processed without blocking the Gradio UI.
- **Thinking/Reasoning Compatible**: Qwen3/3.5/3.6 `<think>` streaming handled natively; dynamic prompt system adapts for, uncensored, nsfw, chat, code.
- **Virtual Environment**: Isolated Python setup in `.venv` with `data` directory for constants, vectors, temp, and history.

### Models Support 
Remember while you can update model support via editing llama.cpp version in the installer.py ie b9999 of whatever the [latest release](https://github.com/ggml-org/llama.cpp/releases) is, but there is also identifiers/handling for each model/variant within the main program, so that wont always work, however...
- Specifically only Qwen versions 3/3.5/3.6/3.8 in 4B-35BA3B, including, Abliterated, Heretic, HuiHui, Uncensored etc. 
- Gguf files in q5 quantization are advised, as scores are 0.1-5% better, unless this would cause excessive overflow into system ram and end up too slow, in which case use minimum q4.
- To find a model, for example [search HuggingFace.Co](https://huggingface.co/models?search=qwen%203.8%20gguf), and locate a gguf file to fit your vram. 
- For, a small competent model and people unsure of which model, here is [Qwen3.8-9B-abliterated-25-GGUF](https://huggingface.co/MegaPanchamZ/Qwen3.8-9B-abliterated-25-GGUF), its good for its size and ok for speed on my 8GB card.
- Generally use a smaller Context Length ie 32768 for a websearch, larger context tend to be slower and use more memory, but there are options for up to, 262144 tokens of Context_Length and 16384 tokens of Batch Output. The newer Qwen models have larger token capacities.
- Gguf/Llama.Cpp does not have Sliding Context window, but the program does have RAG and some other thing, unsure. 

### Notation
- The extra-blank-lines bug plagued development of earlier version Chat-Gradio-Gguf, but this is all fixed now, so rock on advancements in AI.

### Development (carried from windows)
Research...
```
| Library | Strengths | Weaknesses | Best For |
| :--- | :--- | :--- | :--- |
| **`faster-whisper`** | **Fastest CPU inference**, low memory, supports quantization, high accuracy, Windows compatible. | Requires downloading model files (~75MB for `small.en`). | **Real-time transcription**, voice assistants, applications needing low latency. |
| **`Vosk`** | **Very lightweight** (~50MB models), works offline, supports many platforms (including Raspberry Pi). | Slightly lower accuracy than Whisper, fewer advanced features. | Embedded systems, mobile apps, projects where model size is the absolute priority. |
| **`RealtimeSTT`** | Built-in voice activity detection (VAD) and wake word support. | Higher-level abstraction may add overhead; less focused on raw efficiency. | Prototypes and applications that need integrated audio processing features. |
| **`SpeechRecognition`** | Wrapper for multiple engines (Google, Sphinx, etc.), easy to use. | Requires internet for many engines; not fully offline. | Projects that don't require offline operation or have minimal accuracy needs. |
```

### Reasoning
- There is no Think/NoThink button, because most quantized models are NOT intended to run relevantly in modes they are not designed for, as the idea is GGUF are cut down in order to fit in some small/snappy file format. Additionally configuring 2 models would introduce complexity, it would be better to make the same program but for other libraries such as OV, that possibly have Think/NoThink buit-in, but this is not intended as a "Agentic Framework", its more a good/sinmple Chatbot using one-mode-does-all kinds of models.

## Credits
- Qwen-Chatbot was forked from [Chat-Gradio-Gguf](https://github.com/wiseman-timelord/Chat-Gradio-Gguf), a overly-complicated version of Qwen-Chatbot if not on windows and using qwen.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [llama-cpp-python](https://github.com/abetlen/llama-cpp-python), are used for Inference.
- [Gradio](https://gradio.app) is used for the GUI, AI Programming models are widely trained to handle code for this library.
- [Kokoro TTS](https://github.com/hexgrad/kokoro) is used for the TTS that is faster/smaller than the Corqui TTS.
- [Grok](https://grok.com), [Opus](https://claude.ai), [Devin](https://app.devin.ai), were used to create/progress Qwen-Chatbot towards its current state.

### Other/Else
- Old contents from Win10/11...
`````
## Requirements
- **Windows 10-11** — Its for windows, and this time there is no Linux mode code.
- **Python 3.10-3.12** — no version-specific code for other Python versions (3.13 unsupported: Kokoro TTS requires <3.13).
- **Qwen v3 to v3.8, 1B-35B, GGUF** — See models section below.

### Building Requirements 
For compile options; If on PATH, ask AI how to check its on path, and as applicable fix...
- [MSVC++ 2019-2022](https://visualstudio.microsoft.com/vs/older-downloads/) - MSVC with option Desktop Development enabled during install.
- [Git](https://git-scm.com/install/) - Github Program for cloning the sources from github, ensure its on PATH.
- [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) - Need the Vulkan SDK to build for Vulkan.

## Usage
1. Right-click `Qwen-Chatbot.bat` and Run as Administrator.
2. Select `2. Run Installation` to create the `.venv` and install the llama.cpp backend and dependencies.
3. Select `1. Run Main Program` to launch the interface.
4. On the Configuration page, set your model folder, pick the model, and load it.
5. Back on Interactions page, use the features and run your iterations.

## Structure
```
project_root/
│ Qwen-Chatbot.bat      (menu: run / install)
│ installer.py               (standalone installer script)
│ launcher.py                (entry point: startup, shutdown)
├── media/
├── scripts/
│ └── __init__.py
│ └── display.py             (interface, Qt6 browser)
│ └── inference.py           (model loading & inference)
│ └── configure.py           (globals, constants, maps)
│ └── tools.py               (web search, TTS)
│ └── utility.py             (general functions, RAG)
├── data/                    (created by installer)
└── .venv/                   (created by installer)
```







`````
