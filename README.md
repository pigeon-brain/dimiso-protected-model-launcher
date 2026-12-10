# Protected Model Launcher

기존 로컬 Transformers 체크포인트를 암호화해 배포하고, 제작사 공개키와 최소 허용 버전을 확인한 뒤 실행하는 실험용 도구다. 모델 설정, 토크나이저와 safetensors 가중치가 같은 서명·암호화 패키지에 들어간다.

- Ed25519 서명으로 모델 버전, 체크포인트 아카이브 크기와 SHA-256을 검증한다.
- 서명이 유효해도 버전이 최소 허용 버전보다 낮으면 복호화 전에 거부한다.
- AES-256-GCM 인증과 아카이브 전체 해시 비교가 성공해야 모델 로더에 전달한다. Transformers의 원격 코드 로드와 네트워크 모델 다운로드는 비활성화한다.

## 실행

Python 3.11 이상과 `cryptography>=40`이 필요하다. 실제 추론에는 로컬 모델을 지원하는 PyTorch, Transformers, safetensors도 필요하다. 채팅 포맷이 들어 있는 로컬 Transformers 체크포인트로 시험했다.

```bash
python launcher.py keygen demo-keys
python launcher.py pack /path/to/local/checkpoint model-v2.sml --version 2 --signing-key demo-keys/publisher-private.key --aes-key demo-keys/model-aes.key
python launcher.py verify model-v2.sml --publisher-key demo-keys/publisher-public.key --aes-key demo-keys/model-aes.key --minimum-version 2
python launcher.py run model-v2.sml --publisher-key demo-keys/publisher-public.key --aes-key demo-keys/model-aes.key --minimum-version 2 --scratch . --prompt "What is 17 plus 25? Reply with just the number."
```

제작사 개인 서명키는 배포하지 않는다. 이 예시는 제작사와 사용자의 역할을 같은 컴퓨터에서 시험하기 때문에 양쪽 키 파일을 함께 생성한다. 실제 배포에서 제작사 공개키와 최소 버전은 신뢰된 실행 환경이나 검증 서비스가 제공해야 한다.

## 실험 재현

```bash
python benchmark.py /path/to/local/Qwen2.5-1.5B-Instruct --scratch /path/to/scratch --output results.json --device cuda
```

실험은 같은 체크포인트를 버전 1과 2로 각각 서명한다. 승인된 버전 2 검증, 가중치 패키지 1바이트 변조, 태그 변조, 서명 변조, 다른 서명키, 바꿔치기한 해시, 잘못된 복호화 키, 잘린 파일, 과거에 승인된 버전 1의 재사용을 비교한다. 시간은 서명·버전 검사와 패키지 전체 검증으로 나눠 기록하며 승인된 패키지를 다시 불러와 실제 답변을 생성한다. 구버전은 버전 정책만 비교하기 위해 같은 가중치를 사용한다.

### 실측 결과

Windows에서 로컬 Qwen2.5-1.5B-Instruct를 사용했다. 패키지는 약 3.10GB였다.

| 항목 | 결과 |
| --- | --- |
| 정상 패키지 검증 | 5/5 통과 |
| 암호문 1바이트 변조 | 3/3 거부 |
| 인증 태그·서명 변조, 다른 제작사 키, 위조 해시, 잘못된 복호화 키, 잘린 파일 | 각 1/1 거부 |
| 정식 서명된 버전 1 | 최소 버전 1에서 통과, 최소 버전 2에서 50/50 거부 |
| 서명·버전 검사 | 100회 중앙값 0.0513ms |
| 패키지 전체 인증·해시 검사 | 5회 중앙값 2.33초 |
| 정상 파일 실행 | 복호화, 압축 해제, 모델 로딩, 생성까지 32.23초. 모델 응답 `42` |

반복 측정값과 거부 사유는 [results.json](results.json)에 있다.

## 보호 범위

이 실험은 로더의 검증 기능을 평가한다. 현재 구현은 복호화 키를 로컬 파일에서 읽고, 실행 중 평문 체크포인트를 지정한 임시 디렉터리에 쓴다. 검증 정책, 키와 평문을 호스트 관리자로부터 보호하려면 이 기능을 하드웨어 보호 영역 안에 두고 원격 증명에 기반한 키 발급을 연결해야 한다. 이 실험은 그 격리나 키 발급을 검증하지 않는다.
