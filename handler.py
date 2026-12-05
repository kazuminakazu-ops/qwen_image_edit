import runpod
from runpod.serverless.utils import rp_upload
import os
import websocket
import base64
import json
import uuid
import logging
import urllib.request
import urllib.parse
import binascii # Base64 에러 처리를 위해 import
import subprocess
import time
import copy
import shutil
import io


# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# CUDA 검사 및 설정
def check_cuda_availability():
    """CUDA 사용 가능 여부를 확인하고 환경 변수를 설정합니다."""
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("✅ CUDA is available and working")
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'
            return True
        else:
            logger.error("❌ CUDA is not available")
            raise RuntimeError("CUDA is required but not available")
    except Exception as e:
        logger.error(f"❌ CUDA check failed: {e}")
        raise RuntimeError(f"CUDA initialization failed: {e}")

# CUDA 검사 실행
try:
    cuda_available = check_cuda_availability()
    if not cuda_available:
        raise RuntimeError("CUDA is not available")
except Exception as e:
    logger.error(f"Fatal error: {e}")
    logger.error("Exiting due to CUDA requirements not met")
    exit(1)



server_address = os.getenv('SERVER_ADDRESS', '127.0.0.1')
client_id = str(uuid.uuid4())
def save_data_if_base64(data_input, temp_dir, output_filename):
    """
    입력 데이터가 Base64 문자열인지 확인하고, 맞다면 파일로 저장 후 경로를 반환합니다.
    만약 일반 경로 문자열이라면 그대로 반환합니다.
    """
    # 입력값이 문자열이 아니면 그대로 반환
    if not isinstance(data_input, str):
        return data_input

    try:
        # Base64 문자열은 디코딩을 시도하면 성공합니다.
        decoded_data = base64.b64decode(data_input)
        
        # 디렉토리가 존재하지 않으면 생성
        os.makedirs(temp_dir, exist_ok=True)
        
        # 디코딩에 성공하면, 임시 파일로 저장합니다.
        file_path = os.path.abspath(os.path.join(temp_dir, output_filename))
        with open(file_path, 'wb') as f: # 바이너리 쓰기 모드('wb')로 저장
            f.write(decoded_data)
        
        # 저장된 파일의 경로를 반환합니다.
        print(f"✅ Base64 입력을 '{file_path}' 파일로 저장했습니다.")
        return file_path

    except (binascii.Error, ValueError):
        # 디코딩에 실패하면, 일반 경로로 간주하고 원래 값을 그대로 반환합니다.
        print(f"➡️ '{data_input}'은(는) 파일 경로로 처리합니다.")
        return data_input
    
def queue_prompt(prompt):
    url = f"http://{server_address}:8188/prompt"
    logger.info(f"Queueing prompt to: {url}")
    p = {"prompt": prompt, "client_id": client_id}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(url, data=data)
    return json.loads(urllib.request.urlopen(req).read())

def get_image(filename, subfolder, folder_type):
    url = f"http://{server_address}:8188/view"
    logger.info(f"Getting image from: {url}")
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    with urllib.request.urlopen(f"{url}?{url_values}") as response:
        return response.read()

def get_history(prompt_id):
    url = f"http://{server_address}:8188/history/{prompt_id}"
    logger.info(f"Getting history from: {url}")
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read())

def get_images(ws, prompt):
    prompt_id = queue_prompt(prompt)['prompt_id']
    output_images = {}
    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)
            if message['type'] == 'executing':
                data = message['data']
                if data['node'] is None and data['prompt_id'] == prompt_id:
                    break
        else:
            continue

    history = get_history(prompt_id)[prompt_id]
    for node_id in history['outputs']:
        node_output = history['outputs'][node_id]
        images_output = []
        if 'images' in node_output:
            for image in node_output['images']:
                image_data = get_image(image['filename'], image['subfolder'], image['type'])
                # bytes 객체를 base64로 인코딩하여 JSON 직렬화 가능하게 변환
                if isinstance(image_data, bytes):
                    import base64
                    image_data = base64.b64encode(image_data).decode('utf-8')
                images_output.append(image_data)
        output_images[node_id] = images_output

    return output_images

def fetch_images(prompt):
    """ ComfyUI へ接続し、ワークフローを1回実行して出力画像 dict を返す。 """
    ws_url = f"ws://{server_address}:8188/ws?clientId={client_id}"
    logger.info(f"Connecting to WebSocket: {ws_url}")
    http_url = f"http://{server_address}:8188/"
    logger.info(f"Checking HTTP connection to: {http_url}")
    max_http_attempts = 180
    for http_attempt in range(max_http_attempts):
        try:
            response = urllib.request.urlopen(http_url, timeout=5)
            logger.info(f"HTTP 연결 성공 (시도 {http_attempt+1})")
            break
        except Exception as e:
            logger.warning(f"HTTP 연결 실패 (시도 {http_attempt+1}/{max_http_attempts}): {e}")
            if http_attempt == max_http_attempts - 1:
                raise Exception("ComfyUI 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인하세요.")
            time.sleep(1)
    ws = websocket.WebSocket()
    max_attempts = int(180/5)  # 3분 (1초에 한 번씩 시도)
    for attempt in range(max_attempts):
        try:
            ws.connect(ws_url)
            logger.info(f"웹소켓 연결 성공 (시도 {attempt+1})")
            break
        except Exception as e:
            logger.warning(f"웹소켓 연결 실패 (시도 {attempt+1}/{max_attempts}): {e}")
            if attempt == max_attempts - 1:
                raise Exception("웹소켓 연결 시간 초과 (3분)")
            time.sleep(5)
    try:
        return get_images(ws, prompt)
    finally:
        ws.close()


def _first_image(images):
    """ get_images の結果から最初の base64 画像を取り出す。無ければ None。 """
    if not images:
        return None
    for node_id in images:
        if images[node_id]:
            return images[node_id][0]
    return None


def _is_blank_image(image_b64):
    """ base64 画像が実質真っ黒（全面ほぼ無地）なら True。
        数値異常 (NaN) で潰れた出力を検出するためのガード。判定できない場合は False。 """
    try:
        from PIL import Image, ImageStat
        raw = base64.b64decode(image_b64)
        img = Image.open(io.BytesIO(raw)).convert("L")
        stat = ImageStat.Stat(img)
        return stat.mean[0] < 5 and stat.stddev[0] < 1.0
    except Exception:
        return False


def load_workflow(workflow_path):
    with open(workflow_path, 'r') as file:
        return json.load(file)

# 새 워크플로우 파일명: 이미지 개수별
_WORKFLOW_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflow")
_WORKFLOW_FILES = {
    1: "qwen_image_edit_1_1image.json",
    2: "qwen_image_edit_1_2image.json",
    3: "qwen_image_edit_1_3image.json",
}

# 워크플로우별 노드 ID (이미지 개수에 따라 사용)
# 1-image: LoadImage=78, KSampler(seed)=3, prompt=111
# 2-image: 위 + LoadImage2=117
# 3-image: 위 + LoadImage3=119
_NODE_IMAGE_1 = "78"
_NODE_IMAGE_2 = "117"
_NODE_IMAGE_3 = "119"
_NODE_SEED = "3"
_NODE_PROMPT = "111"
_NODE_WIDTH = "128"   # 현재 워크플로우에는 없음(선택 적용)
_NODE_HEIGHT = "129"  # 현재 워크플로우에는 없음(선택 적용)

# ------------------------------
# 입력 처리 유틸 (path/url/base64)
# ------------------------------
def process_input(input_data, temp_dir, output_filename, input_type):
    """입력 데이터를 처리하여 파일 경로를 반환하는 함수
    - input_type: "path" | "url" | "base64"
    """
    if input_type == "path":
        logger.info(f"📁 경로 입력 처리: {input_data}")
        return input_data
    elif input_type == "url":
        logger.info(f"🌐 URL 입력 처리: {input_data}")
        os.makedirs(temp_dir, exist_ok=True)
        file_path = os.path.abspath(os.path.join(temp_dir, output_filename))
        return download_file_from_url(input_data, file_path)
    elif input_type == "base64":
        logger.info("🔢 Base64 입력 처리")
        return save_base64_to_file(input_data, temp_dir, output_filename)
    else:
        raise Exception(f"지원하지 않는 입력 타입: {input_type}")

def download_file_from_url(url, output_path):
    """URL에서 파일을 다운로드하는 함수"""
    try:
        result = subprocess.run([
            'wget', '-O', output_path, '--no-verbose', url
        ], capture_output=True, text=True)
        if result.returncode == 0:
            logger.info(f"✅ URL에서 파일을 성공적으로 다운로드했습니다: {url} -> {output_path}")
            return output_path
        else:
            logger.error(f"❌ wget 다운로드 실패: {result.stderr}")
            raise Exception(f"URL 다운로드 실패: {result.stderr}")
    except subprocess.TimeoutExpired:
        logger.error("❌ 다운로드 시간 초과")
        raise Exception("다운로드 시간 초과")
    except Exception as e:
        logger.error(f"❌ 다운로드 중 오류 발생: {e}")
        raise Exception(f"다운로드 중 오류 발생: {e}")

def save_base64_to_file(base64_data, temp_dir, output_filename):
    """Base64 데이터를 파일로 저장하는 함수"""
    try:
        decoded_data = base64.b64decode(base64_data)
        os.makedirs(temp_dir, exist_ok=True)
        file_path = os.path.abspath(os.path.join(temp_dir, output_filename))
        with open(file_path, 'wb') as f:
            f.write(decoded_data)
        logger.info(f"✅ Base64 입력을 '{file_path}' 파일로 저장했습니다.")
        return file_path
    except (binascii.Error, ValueError) as e:
        logger.error(f"❌ Base64 디코딩 실패: {e}")
        raise Exception(f"Base64 디코딩 실패: {e}")

# ------------------------------
# 入力画像を ComfyUI の input フォルダへ配置
# ------------------------------
_INPUT_DIR = os.getenv("COMFYUI_INPUT_DIR", "/ComfyUI/input")


def to_input_ref(path, task_id):
    """ LoadImage に渡す参照を返す。新しい ComfyUI は input フォルダ外の画像を
        検証で拒否する (Invalid image file) ため、ファイルを
        /ComfyUI/input/<task_id>/ へコピーし、input フォルダからの
        相対パス ("<task_id>/<ファイル名>") を返す。 """
    dest_dir = os.path.join(_INPUT_DIR, task_id)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(path))
    if os.path.abspath(path) != os.path.abspath(dest):
        shutil.copyfile(path, dest)
    return f"{task_id}/{os.path.basename(path)}"


# ------------------------------
# LoRA サポート (任意入力 "loras")
# ------------------------------
_LORA_DIR = os.getenv("COMFYUI_LORA_DIR", "/ComfyUI/models/loras")
_NODE_SAMPLING = "66"          # ModelSamplingAuraFlow
_LORA_NODE_ID_START = 900      # 注入ノード ID: 900, 901, 902
_MAX_LORAS = 3


def resolve_lora_url(url):
    """ "hf:repo_id/path/file.safetensors" -> "https://huggingface.co/<repo_id>/resolve/main/<path>"
        それ以外 (https://...) はそのまま返す。 """
    if isinstance(url, str) and url.startswith("hf:"):
        parts = url[3:].split("/")
        if len(parts) < 3:
            raise ValueError(f"hf: 形式が不正です: {url}")
        repo_id = "/".join(parts[:2])
        path = "/".join(parts[2:])
        return f"https://huggingface.co/{repo_id}/resolve/main/{path}"
    return url


def download_lora(url):
    """ LoRA を _LORA_DIR にダウンロードし、ファイル名 (basename) を返す。
        同名ファイルが存在しサイズ>0なら省略 (キャッシュ)。失敗時は URL を含む例外。 """
    resolved = resolve_lora_url(url)
    filename = os.path.basename(urllib.parse.urlparse(resolved).path)
    if not filename:
        raise ValueError(f"LoRA のファイル名が特定できません: {url}")
    dest = os.path.join(_LORA_DIR, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        logger.info(f"✅ LoRA キャッシュ使用: {filename}")
        return filename
    os.makedirs(_LORA_DIR, exist_ok=True)
    result = subprocess.run(["wget", "-O", dest, "--no-verbose", resolved],
                            capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(dest) or os.path.getsize(dest) == 0:
        raise Exception(f"LoRA ダウンロード失敗: {url} (resolved: {resolved}): {result.stderr}")
    logger.info(f"✅ LoRA ダウンロード完了: {url} -> {dest}")
    return filename


def inject_loras(workflow, lora_specs):
    """ 純関数: ノード66 の inputs.model の接続先 (通常89) の後ろに LoraLoaderModelOnly を
        900, 901, 902 と直列追加し、66 を最後の注入ノードへ向け替えた新しい dict を返す。
        lora_specs: [(filename, strength), ...]。空なら無変更のコピー。入力 dict は変更しない。 """
    wf = copy.deepcopy(workflow)
    if not lora_specs:
        return wf
    prev = wf[_NODE_SAMPLING]["inputs"]["model"]
    for i, (filename, strength) in enumerate(lora_specs):
        node_id = str(_LORA_NODE_ID_START + i)
        wf[node_id] = {
            "inputs": {"lora_name": filename, "strength_model": strength, "model": prev},
            "class_type": "LoraLoaderModelOnly",
            "_meta": {"title": "LoraLoaderModelOnly (user LoRA)"},
        }
        prev = [node_id, 0]
    wf[_NODE_SAMPLING]["inputs"]["model"] = prev
    return wf


def handler(job):
    job_input = job.get("input", {})

    logger.info(f"Received job input: {job_input}")
    task_id = f"task_{uuid.uuid4()}"

    # ------------------------------
    # 이미지 입력 수집 (1개 / 2개 / 3개)
    # 지원 키: image_path | image_url | image_base64
    #         image_path_2 | image_url_2 | image_base64_2
    #         image_path_3 | image_url_3 | image_base64_3
    # ------------------------------
    image_paths = []

    for i, suffix in enumerate([ "", "_2", "_3" ], start=1):
        path_key = f"image_path{suffix}"
        url_key = f"image_url{suffix}"
        b64_key = f"image_base64{suffix}"
        fname = f"input_image_{i}.jpg"
        if path_key in job_input:
            image_paths.append(process_input(job_input[path_key], task_id, fname, "path"))
        elif url_key in job_input:
            image_paths.append(process_input(job_input[url_key], task_id, fname, "url"))
        elif b64_key in job_input:
            image_paths.append(process_input(job_input[b64_key], task_id, fname, "base64"))
        else:
            break

    num_images = len(image_paths)
    if num_images == 0:
        return {"error": "최소 1개의 이미지 입력이 필요합니다. (image_path / image_url / image_base64 중 하나)"}

    if num_images not in _WORKFLOW_FILES:
        return {"error": f"지원하는 이미지 개수는 1, 2, 3개입니다. 입력된 이미지: {num_images}개"}

    workflow_filename = _WORKFLOW_FILES[num_images]
    workflow_path = os.path.join(_WORKFLOW_BASE, workflow_filename)
    if not os.path.exists(workflow_path):
        return {"error": f"워크플로우 파일을 찾을 수 없습니다: {workflow_path}"}

    prompt = load_workflow(workflow_path)

    # 노드 번호는 각 워크플로우 JSON과 동일하게 사용
    prompt[_NODE_IMAGE_1]["inputs"]["image"] = to_input_ref(image_paths[0], task_id)
    if num_images >= 2:
        prompt[_NODE_IMAGE_2]["inputs"]["image"] = to_input_ref(image_paths[1], task_id)
    if num_images >= 3:
        prompt[_NODE_IMAGE_3]["inputs"]["image"] = to_input_ref(image_paths[2], task_id)

    prompt[_NODE_PROMPT]["inputs"]["prompt"] = job_input.get("prompt", "")
    if _NODE_SEED in prompt and "seed" in job_input:
        prompt[_NODE_SEED]["inputs"]["seed"] = job_input["seed"]
    if _NODE_WIDTH in prompt and "width" in job_input:
        prompt[_NODE_WIDTH]["inputs"]["value"] = job_input["width"]
    if _NODE_HEIGHT in prompt and "height" in job_input:
        prompt[_NODE_HEIGHT]["inputs"]["value"] = job_input["height"]

    # LoRA (任意): ダウンロードしてワークフローへ注入
    loras_input = job_input.get("loras") or []
    if loras_input:
        if not isinstance(loras_input, list) or len(loras_input) > _MAX_LORAS:
            return {"error": f"loras は最大{_MAX_LORAS}件までの配列で指定してください"}
        try:
            lora_specs = []
            for entry in loras_input:
                url = entry.get("url")
                if not url:
                    return {"error": f"loras の各要素には url が必要です: {entry}"}
                strength = float(entry.get("strength", 1.0))
                lora_specs.append((download_lora(url), strength))
        except Exception as e:
            return {"error": f"LoRA の準備に失敗しました: {e}"}
        prompt = inject_loras(prompt, lora_specs)

    images = fetch_images(prompt)
    result = _first_image(images)

    # 真っ黒な結果（数値異常で潰れた出力）は seed を変えて1回だけ自動リトライする
    if result is not None and _is_blank_image(result):
        logger.warning("⚠️ Blank (black) result detected; retrying once with a different seed")
        if _NODE_SEED in prompt:
            try:
                prompt[_NODE_SEED]["inputs"]["seed"] = int(prompt[_NODE_SEED]["inputs"].get("seed", 0)) + 1
            except Exception:
                pass
        images = fetch_images(prompt)
        result = _first_image(images)
        if result is not None and _is_blank_image(result):
            return {"error": "Generated image was blank (numeric failure in the worker). Please retry."}

    if result is None:
        return {"error": "이미지를 생성할 수 없습니다."}
    return {"image": result}

runpod.serverless.start({"handler": handler})