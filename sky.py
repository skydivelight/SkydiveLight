"""Source checkout bootstrap. Once installed, skydivelight runs in the selected environment."""
import os
import subprocess
import sys


def main(argv):
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 or newer is required")
    if argv[:1] == ["install"]:
        from tools.install import install
        return install(argv[1:])
    if argv[:1] == ["basalt"]:
        from deployment.basalt_stack import main as desktop
        return desktop(argv[1:])
    if argv[:1] == ["doctor"] and "--preflight" in argv:
        from tools.preflight import main as preflight
        return preflight(argv[1:])
    if not argv or argv[0] in ("-h", "--help"):
        print("python sky.py install --help  |  python sky.py COMMAND [OPTIONS]")
        print("Windows client + Harness + Basalt: python sky.py basalt --help")
        print("Before installation: python sky.py doctor {server,harness,asr,client} --preflight")
        from skydivelight.cli import parser
        return parser().print_help()
    if "--daily-image" in argv and (argv[0] == "serve" or argv[:2] == ["doctor", "engine"]):
        from tools.daily_image import launch
        return launch(argv)
    from skydivelight.settings import home
    role = argv[1] if argv[0] == "doctor" and len(argv) > 1 else argv[0]
    role = {"serve": "engine", "harness": "runtime"}.get(role, role)
    if role not in ("engine", "runtime", "client", "asr", "download"):
        sys.exit("Unknown role. Run python sky.py --help")
    # The CPU backend also runs directly from a checkout in the user's uv environment.
    if role == "asr" and ("--backend=sensevoice" in argv or any(
            pair == ("--backend", "sensevoice") for pair in zip(argv, argv[1:]))):
        from skydivelight.cli import main as run
        return run(argv)
    roles = ["download", "engine", "asr"] if role == "download" else [role]
    folder = "Scripts" if sys.platform == "win32" else "bin"
    name = "skydivelight.exe" if sys.platform == "win32" else "skydivelight"
    for candidate in roles:
        launcher = home() / ("venv-" + candidate) / folder / name
        if launcher.is_file():
            command = [str(launcher), *argv]
            if sys.platform == "win32":
                return subprocess.call(command)
            os.execv(launcher, command)
    sys.exit(f"Run python sky.py install {role} first. For --current use skydivelight directly.")


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
