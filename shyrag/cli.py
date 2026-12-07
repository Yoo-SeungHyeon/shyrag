from __future__ import annotations

import argparse
import sys

from shyrag import compose
from shyrag.config import RagConfig
from shyrag.errors import RagError


def _print_statuses(items) -> None:
    for s in items:
        mark = "OK" if s.healthy else "DOWN"
        print(f"  [{mark:4s}] {s.name:7s} ({s.container_state:11s})  {s.url}  {s.detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shyrag", description="shyrag 라이브러리 내장 Docker Compose 제어 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("up", help="Docker 서비스 기동 (기본: all)")
    p_up.add_argument("--services", "-s", default="all", help="기동할 서비스: all | tools | models | embed,rerank,parse")
    p_up.add_argument("--models-dir", default=None, help="로컬 모델 디렉터리 경로 (생략 시 Docker 볼륨 사용)")
    p_up.add_argument("--gpu-id", default="0", help="사용할 NVIDIA GPU 인덱스 (기본: 0)")
    p_up.add_argument("--no-reuse", action="store_true", help="이미 떠 있는 포트가 있어도 재사용하지 않음")
    p_up.add_argument("--no-build", action="store_true", help="Docker 이미지 빌드 생략")
    p_up.add_argument("--no-wait", action="store_true", help="헬스체크 대기 생략")
    p_up.add_argument("--timeout", type=int, default=900, help="서비스 헬스체크 대기 시간(초)")

    p_down = sub.add_parser("down", help="Docker 서비스 중지 및 제거")
    p_down.add_argument("--volumes", "-v", action="store_true", help="모델 볼륨까지 함께 삭제")

    sub.add_parser("status", help="고정 서비스(8002~8005) 상태 확인")
    sub.add_parser("doctor", help="Docker·GPU·서비스 엔드포인트 종합 진단")

    p_logs = sub.add_parser("logs", help="컨테이너 로그 조회")
    p_logs.add_argument("service", nargs="?", default=None, help="서비스 이름 (tools|embed|rerank|parse)")
    p_logs.add_argument("--tail", type=int, default=100, help="출력할 마지막 줄 수")
    p_logs.add_argument("-f", "--follow", action="store_true", help="실시간 로그 추적")

    args = parser.parse_args(argv)

    try:
        cfg = RagConfig.from_env()
        if args.command == "up":
            items = compose.up(
                services=args.services,
                models_dir=args.models_dir,
                gpu_id=args.gpu_id,
                reuse_existing=not args.no_reuse,
                build=not args.no_build,
                wait=not args.no_wait,
                timeout=args.timeout,
                config=cfg,
            )
            print("서비스 상태:")
            _print_statuses(items)
            return 0

        if args.command == "down":
            compose.down(remove_volumes=args.volumes)
            print("shyrag 컨테이너를 중지했습니다.")
            return 0

        if args.command == "status":
            _print_statuses(compose.status(config=cfg))
            return 0

        if args.command == "doctor":
            rep = compose.doctor(config=cfg)
            print(f"Docker : {'OK' if rep.docker_ok else 'FAIL'} ({rep.docker_detail})")
            gpu_str = f"{rep.gpu_name} ({rep.gpu_vram_mb:,} MB)" if rep.gpu_name else "없음 (CPU 전용: 'shyrag up -s tools' 사용)"
            print(f"GPU    : {gpu_str}")
            print("서비스 :")
            _print_statuses(rep.services)
            return 0 if rep.docker_ok else 1

        if args.command == "logs":
            out = compose.logs(args.service, tail=args.tail, follow=args.follow)
            if out:
                print(out, end="")
            return 0
    except (RagError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
