# Mafia Night

사용자 1명과 서로 다른 기억·성격·판단 상태를 가진 AI 참가자 7명이 함께 플레이하는 8인 마피아 게임입니다. FastAPI 기반 게임 서버와 WebSocket 실시간 진행, PostgreSQL 영속 저장, Redis 상태·락·이벤트 전달, ChatKU 호환 LLM 호출을 하나의 서비스로 구성했습니다.

## 실행 화면

### 게임 입장

![Mafia Night 시작 화면](docs/images/landing.png)

### 8인 마피아 게임

![Mafia Night 게임 화면](docs/images/gameplay.png)

## 주요 기능

- 8인 구성: 마피아 2명, 경찰 1명, 의사 1명, 시민 4명
- 사용자 좌석·성격·역할과 게임 시드를 매 게임 무작위 배정
- 독립된 관점과 기억을 가진 AI 참가자 7명
- 낮 토론, 반론, 후보 지목, 최후 변론, 처형 찬반 투표, 밤 행동 진행
- 경찰 조사, 의사 보호, 마피아 공격과 역할 사칭·반박 대화
- 사용자 발언·답장·투표·밤 행동을 실시간으로 처리
- 사망 연출과 관전 모드, 게임 종료 후 역할 및 주요 사건 공개
- 새로고침·서버 재시작 이후 게임 상태 복구
- ChatKU 장애 시 규칙 기반 Agent로 안전하게 전환
- 2D 픽셀 아트 기반 반응형 게임 화면

## 게임 구성과 흐름

| 역할 | 인원 | 행동 |
| --- | ---: | --- |
| 마피아 | 2 | 밤마다 제거할 참가자를 선택합니다. |
| 경찰 | 1 | 밤마다 한 명을 조사해 마피아 여부를 확인합니다. |
| 의사 | 1 | 밤마다 자신을 포함한 생존자 한 명을 보호합니다. |
| 시민 | 4 | 대화와 투표 기록을 바탕으로 마피아를 찾습니다. |

게임은 `역할 확인 → 첫 번째 밤 → 아침 → 낮 토론 → 후보 지목 투표 → 최후 변론 → 처형 찬반 투표 → 밤` 순서로 진행됩니다. 사용자가 사망하면 같은 화면에서 남은 게임을 관전할 수 있습니다.

## 멀티 Agent 구조

AI 참가자는 게임 논리상 서로 독립된 `AgentRuntime`을 사용합니다. 각 Runtime에는 자신의 역할, 공개 대화로 확인한 사건, 이전 판단, 관계 인식, 비공개 조사 결과와 현재 전략만 전달됩니다. 다른 참가자의 실제 역할이나 내부 의심도는 볼 수 없습니다. 마피아만 동료 정보를 공유합니다.

`DialogueDirector`는 질문과 답변, 역할 주장, 조사 결과 충돌, 투표 의향과 실제 표의 차이, 생존 여부와 날짜별 사건을 구조화해 다음 발언에 제공합니다. LLM 응답은 Pydantic 스키마와 근거 검증을 통과해야 공개되며, 잘못된 인물 언급이나 존재하지 않는 발언 인용은 보정 또는 규칙 기반 응답으로 대체됩니다.

## 기술 구성

- Backend: Python 3.12, FastAPI, Pydantic
- Realtime: WebSocket, Redis Pub/Sub
- Database: PostgreSQL 16, SQLAlchemy Async, Alembic
- Agent: ChatKU OpenAI 호환 API, rule-based fallback
- Frontend: Vanilla JavaScript, CSS, Vite, TypeScript check, ESLint
- Runtime: Docker Compose

## 빠른 실행: Docker Compose

### 1. 환경변수 준비

```bash
cp .env.example .env
```

외부 ChatKU API를 사용하려면 `.env`에서 다음 값을 입력합니다.

```env
LLM_PROVIDER=chatku
CHATKU_BASE_URL=https://your-chatku-compatible-endpoint/v1
CHATKU_API_KEY=your-api-key
CHATKU_MODEL=your-model-name
SECRET_KEY=replace-with-a-long-random-secret
```

API 없이 규칙 기반으로 실행하려면 다음과 같이 설정합니다.

```env
LLM_PROVIDER=rule_based
```

### 2. 최신 이미지 빌드 및 실행

```bash
docker compose down --remove-orphans
docker compose build --no-cache backend
docker compose up -d
docker compose ps
docker compose logs -f backend
```

로그 확인을 끝낼 때 `Ctrl+C`를 눌러도 컨테이너는 계속 실행됩니다.

### 3. 접속

- 게임: http://localhost:8000
- 준비 상태: http://localhost:8000/api/health/ready

서비스 종료:

```bash
docker compose down
```

## 로컬 개발 실행

### Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn src.app:app --reload
```

PostgreSQL과 Redis 없이 빠르게 확인하려면 `.env`를 다음처럼 설정합니다.

```env
SERVICE_MODE=false
LLM_PROVIDER=rule_based
DATABASE_URL=
REDIS_URL=
FAST_GAME=true
```

### Frontend 검사 및 빌드

```bash
npm ci
npm run lint
npm run typecheck
npm run build
```

Vite production 결과는 `dist/`에 생성됩니다. Docker 빌드에서는 이 결과를 FastAPI 정적 파일 디렉터리에 복사합니다.

## 테스트

외부 API와 인프라 없이 전체 테스트를 실행할 수 있습니다.

```bash
DATABASE_URL= REDIS_URL= LLM_PROVIDER=rule_based FAST_GAME=true \
python -m unittest discover -s tests -v
```

추가 검사:

```bash
python -m compileall -q src tests migrations
npm run lint
npm run typecheck
npm run build
docker compose config --quiet
```

게임 품질 시뮬레이션:

```bash
python -m src.quality_eval --help
```

## 프로젝트 구조

```text
agent_mafia_mvp/
├── src/                        # FastAPI와 게임·Agent 핵심 코드
│   ├── app.py                  # REST/WebSocket 진입점
│   ├── game.py                 # 역할, 투표, 밤 행동, 승리 조건
│   ├── human_game.py           # 인간 참여 게임 진행 오케스트레이터
│   ├── agents.py               # ChatKU 및 규칙 기반 Agent
│   ├── agent_runtime.py        # 참가자별 관점·기억 격리
│   ├── dialogue.py             # 대화 문맥과 근거 검증
│   ├── models.py               # 게임·Agent 데이터 모델
│   ├── provider.py             # Agent provider 인터페이스
│   ├── quality_eval.py         # 게임 품질 평가 도구
│   └── infrastructure/         # PostgreSQL·Redis 저장소
├── static/                     # 게임 UI와 픽셀 아트 에셋
├── tests/                      # Backend·대화·UI 계약 테스트
├── migrations/                 # Alembic 마이그레이션
├── docs/images/                # README 실행 화면
├── Dockerfile
├── docker-compose.yml
├── alembic.ini
├── requirements.txt
└── package.json
```

## 주요 환경변수

| 변수 | 설명 |
| --- | --- |
| `LLM_PROVIDER` | `chatku` 또는 `rule_based` |
| `CHATKU_BASE_URL` | ChatKU 호환 API 기본 URL |
| `CHATKU_API_KEY` | ChatKU API 키 |
| `CHATKU_MODEL` | 기본 Agent 모델 |
| `CHATKU_MAX_CONCURRENCY` | 동시에 호출할 최대 Agent 요청 수 |
| `DATABASE_URL` | PostgreSQL async 연결 문자열 |
| `REDIS_URL` | Redis 연결 문자열 |
| `SECRET_KEY` | 게임 세션 서명 키 |
| `FAST_GAME` | 테스트용 진행 지연 제거 여부 |
| `AI_MESSAGE_DELAY_MIN/MAX` | AI 메시지 사이의 표시 간격 |
| `DAY_MIN_DIALOGUE_MESSAGES` | 낮 토론의 최소 AI 발언 수 |
| `VOTE_GRACE_SECONDS` | 투표 전 사용자 입력 유예 시간 |

전체 기본값과 선택 항목은 [.env.example](.env.example)에서 확인할 수 있습니다.

## API 개요

- `POST /api/play`: 인간 참여 게임 생성
- `GET /api/play/{game_id}`: 사용자 전용 상태 복구
- `POST /api/play/{game_id}/actions`: 발언, 투표, 밤 행동 제출
- `WS /ws/play/{game_id}`: 사용자 전용 실시간 게임 이벤트
- `GET /api/health/ready`: PostgreSQL·Redis 포함 준비 상태 확인

관리용 simulation API는 `ADMIN_API_KEY`가 설정된 경우에만 활성화됩니다.

## 보안 주의사항

- `.env`, API 키, 실제 게임 데이터는 커밋하지 마세요.
- 공개 배포에서는 `SECRET_KEY`와 `ADMIN_API_KEY`를 별도의 긴 무작위 값으로 설정하세요.
- 운영 환경에서는 PostgreSQL 비밀번호와 외부 공개 포트를 기본값 그대로 사용하지 마세요.

## License

별도의 라이선스를 추가하기 전까지 모든 권리는 프로젝트 작성자에게 있습니다.
