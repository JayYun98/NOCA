import importlib.util
import sys
import types
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
LINUX_SSH_SETUP = REPO_ROOT / "linux_ssh_setup.py"
REQUIREMENTS_TXT = REPO_ROOT / "requirements.txt"


def load_module(module_name: str, module_path: Path):
    if "paramiko" not in sys.modules:
        paramiko = types.ModuleType("paramiko")
        paramiko.SSHClient = object
        paramiko.AutoAddPolicy = object
        ssh_exception = types.ModuleType("paramiko.ssh_exception")
        ssh_exception.AuthenticationException = type(
            "AuthenticationException", (Exception,), {}
        )
        ssh_exception.SSHException = type("SSHException", (Exception,), {})
        paramiko.ssh_exception = ssh_exception
        sys.modules["paramiko"] = paramiko
        sys.modules["paramiko.ssh_exception"] = ssh_exception

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"Unable to load module spec from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeLinuxSSHSetup:
    def __init__(
        self,
        config,
        ports_ready=True,
        xauthority="/run/user/1000/gdm/Xauthority",
        sudo_xauthority=None,
        no_xauthority=False,
    ):
        module = load_module("linux_ssh_setup", LINUX_SSH_SETUP)
        self.impl = module.LinuxSSHSetup.__new__(module.LinuxSSHSetup)
        self.impl.hostname = "ubuntu-host"
        self.impl.username = "ubuntu"
        self.impl.password = "secret"
        self.impl.port = 22
        self.impl.ssh_client = object()
        self.impl.config = config
        self.impl.config_file = "test"
        self.impl.target_dir = config.get("TARGET_DIR", "/opt/noca-services")
        self.impl.service_ports = config.get("SERVICE_PORTS", "8000,8001,8002").split(
            ","
        )
        self.impl.logger = _NullLogger()
        self.commands = []
        self.command_options = []
        self.interactive_commands = []
        self.impl.execute = self.execute
        self.impl.execute_interactive = self.execute_interactive
        self.impl.setup_environment_variables = lambda: True
        self.impl.check_listening_ports = lambda: ports_ready
        self.venv_installed = False
        self.xauthority = xauthority
        self.sudo_xauthority = sudo_xauthority
        self.no_xauthority = no_xauthority

    def execute(self, command, timeout=300, use_sudo=None):
        self.commands.append(command)
        self.command_options.append({"command": command, "use_sudo": use_sudo})
        if "python3.11 --version || python3 --version" in command:
            return True, "bash: line 1: python3.11: command not found\nPython 3.12.3", ""
        if "mktemp -d" in command and "python3 -m venv" in command:
            if self.venv_installed:
                return True, "", ""
            return False, "", "No module named venv"
        if "python3 -c 'import sys" in command:
            return True, "3.12", ""
        if "cat /etc/os-release" in command:
            return True, 'ID="ubuntu"\nID_LIKE="debian"\n', ""
        if "apt-get install -y python3.12-venv" in command:
            self.venv_installed = True
            return True, "", ""
        if "__NOCA_NO_XAUTHORITY__" in command and "env -u XAUTHORITY" in command:
            if self.no_xauthority:
                return True, "__NOCA_NO_XAUTHORITY__\n", ""
            return True, "", "Authorization required"
        if "from Xlib import display" in command:
            if "NOCA_XAUTH_OUT" in command:
                if self.sudo_xauthority:
                    return True, "/home/ubuntu/.noca-xauthority\n", ""
                return False, "", "Authorization required"
            if self.xauthority:
                return True, f"{self.xauthority}\n", ""
            return False, "", "Authorization required"
        if "ss -ltn" in command:
            return True, "LISTEN 0 4096 0.0.0.0:5900 0.0.0.0:*", ""
        return True, "", ""

    def execute_interactive(self, commands, timeout=300):
        self.interactive_commands = commands
        return True, "", ""


class _NullLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


class ExistingVNCTests(unittest.TestCase):
    def test_apt_package_install_refreshes_metadata_and_retries_once(self):
        setup = FakeLinuxSSHSetup({})
        commands = []
        install_command = "apt-get install -y xfce4 xfce4-goodies"

        def execute(command, timeout=300, use_sudo=None):
            commands.append(command)
            if command == install_command:
                return False, "", "404 Not Found"
            return True, "", ""

        setup.impl.execute = execute

        success, _, _ = setup.impl._execute_package_command_with_apt_retry(
            install_command
        )

        self.assertTrue(success)
        self.assertEqual(
            commands,
            [
                install_command,
                "apt-get update",
                "apt-get install --fix-missing -y xfce4 xfce4-goodies",
            ],
        )

    def test_xauthority_probe_declares_xlib_dependency(self):
        setup_contents = LINUX_SSH_SETUP.read_text(encoding="utf-8")
        requirements = REQUIREMENTS_TXT.read_text(encoding="utf-8").lower()

        self.assertIn("from Xlib import display", setup_contents)
        self.assertIn("python-xlib>=0.33", requirements)

    def test_existing_vnc_mode_verifies_port_without_installing_or_starting_vnc(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            }
        )

        self.assertTrue(setup.impl.setup_vnc())

        executed = "\n".join(setup.commands)
        self.assertIn("5900", executed)
        self.assertNotIn("apt-get install", executed)
        self.assertNotIn("vncpasswd", executed)
        self.assertNotIn("systemctl start", executed)
        self.assertNotIn("Xvnc", executed)

    def test_existing_vnc_mode_starts_services_on_display_zero_without_rewriting_xauthority(
        self,
    ):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            }
        )

        self.assertTrue(setup.impl._run_setup_scripts())

        self.assertIn("export DISPLAY=:0", setup.interactive_commands)
        self.assertIn(
            "export XAUTHORITY=/run/user/1000/gdm/Xauthority",
            setup.interactive_commands,
        )
        self.assertIn("export TERMINAL_USE_RELOAD=0", setup.interactive_commands)
        self.assertIn("export NOCA_START_MODE=background", setup.interactive_commands)
        self.assertNotIn("./start.sh", setup.interactive_commands)
        self.assertTrue(
            any("nohup bash -lc" in command for command in setup.interactive_commands)
        )
        self.assertTrue(
            any(
                "export BROWSER_PORT=8001" in command
                and "cd browser_controller && exec ../venv/bin/python launcher.py" in command
                for command in setup.interactive_commands
            )
        )
        self.assertTrue(
            any(
                "logs/browser_controller.log" in command
                for command in setup.interactive_commands
            )
        )
        self.assertNotIn("sudo rm -rf ~/.Xauthority", setup.interactive_commands)
        self.assertNotIn(
            "env -u XAUTHORITY xauth add :1 . $(mcookie)",
            setup.interactive_commands,
        )

    def test_existing_vnc_mode_can_override_display_independent_of_port(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "VNC_DISPLAY": ":1",
                "TARGET_DIR": "/opt/noca-services",
            },
            xauthority="/tmp/display-one.Xauthority",
        )

        self.assertTrue(setup.impl.setup_vnc())
        self.assertTrue(setup.impl._run_setup_scripts())

        executed = "\n".join(setup.commands)
        self.assertIn("5900", executed)
        self.assertIn("/tmp/.X11-unix/X1", executed)
        self.assertIn("export DISPLAY=:1", setup.interactive_commands)

    def test_managed_vnc_mode_keeps_default_display_one(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_PORT": "5901",
                "TARGET_DIR": "/opt/noca-services",
            }
        )

        self.assertTrue(setup.impl._run_setup_scripts())

        self.assertIn("export DISPLAY=:1", setup.interactive_commands)

    def test_run_setup_scripts_fails_when_services_do_not_listen(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            },
            ports_ready=False,
        )

        self.assertFalse(setup.impl._run_setup_scripts())

    def test_existing_vnc_mode_fails_before_starting_when_xauthority_is_unverified(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            },
            xauthority=None,
        )

        self.assertFalse(setup.impl._run_setup_scripts())
        self.assertFalse(
            any("nohup bash -lc" in command for command in setup.interactive_commands)
        )

    def test_existing_vnc_mode_copies_valid_sudo_xauthority_for_service_user(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            },
            xauthority=None,
            sudo_xauthority="/run/user/128/gdm/Xauthority",
        )

        self.assertTrue(setup.impl._run_setup_scripts())

        sudo_probe_calls = [
            options
            for options in setup.command_options
            if "NOCA_XAUTH_OUT" in options["command"]
        ]
        self.assertTrue(sudo_probe_calls)
        self.assertTrue(all(call["use_sudo"] is True for call in sudo_probe_calls))
        self.assertIn("${VNC_XAUTHORITY:-}", sudo_probe_calls[0]["command"])
        self.assertIn(
            "export XAUTHORITY=/home/ubuntu/.noca-xauthority",
            setup.interactive_commands,
        )

    def test_existing_vnc_mode_allows_xhost_authorized_display_without_xauthority(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            },
            xauthority=None,
            no_xauthority=True,
        )

        self.assertTrue(setup.impl._run_setup_scripts())

        self.assertIn("unset XAUTHORITY", setup.interactive_commands)
        self.assertNotIn(
            "export XAUTHORITY=__NOCA_NO_XAUTHORITY__",
            setup.interactive_commands,
        )

    def test_existing_vnc_mode_searches_gnome_wayland_xauthority_candidates(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            },
            xauthority=None,
        )

        self.assertIsNone(setup.impl._resolve_existing_vnc_xauthority(":0"))

        executed = "\n".join(setup.commands)
        self.assertIn(".mutter-Xwaylandauth.*", executed)
        self.assertIn("*waylandauth*", executed)
        self.assertIn("noca-xauth: candidate failed", executed)

    def test_existing_vnc_mode_sudo_searches_proc_env_and_localhome_candidates(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            },
            xauthority=None,
        )

        self.assertIsNone(setup.impl._resolve_existing_vnc_xauthority(":0"))

        sudo_probe_calls = [
            options
            for options in setup.command_options
            if "NOCA_XAUTH_OUT" in options["command"]
        ]
        self.assertTrue(sudo_probe_calls)
        sudo_command = sudo_probe_calls[0]["command"]
        self.assertIn("/proc/[0-9]*/environ", sudo_command)
        self.assertIn("/localhome", sudo_command)
        self.assertIn("XDG_RUNTIME_DIR=", sudo_command)
        self.assertIn("env_text=$({ tr", sudo_command)
        self.assertIn('} 2>/dev/null || true)', sudo_command)

    def test_existing_vnc_mode_uses_configured_xauthority_candidate(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "VNC_XAUTHORITY": "/tmp/valid.Xauthority",
                "TARGET_DIR": "/opt/noca-services",
            },
            xauthority="/tmp/valid.Xauthority",
        )

        self.assertTrue(setup.impl._run_setup_scripts())

        executed = "\n".join(setup.commands)
        self.assertIn("/tmp/valid.Xauthority", executed)
        self.assertIn(
            "export XAUTHORITY=/tmp/valid.Xauthority",
            setup.interactive_commands,
        )

    def test_existing_vnc_xauthority_probe_bypasses_auto_sudo(self):
        setup = FakeLinuxSSHSetup(
            {
                "VNC_MODE": "existing",
                "VNC_PORT": "5900",
                "TARGET_DIR": "/opt/noca-services",
            }
        )

        self.assertEqual(
            setup.impl._resolve_existing_vnc_xauthority(":0"),
            "/run/user/1000/gdm/Xauthority",
        )

        probe_calls = [
            options
            for options in setup.command_options
            if "from Xlib import display" in options["command"]
        ]
        self.assertTrue(probe_calls)
        self.assertTrue(all(call["use_sudo"] is False for call in probe_calls))

    def test_existing_ubuntu_python_installs_matching_venv_package(self):
        setup = FakeLinuxSSHSetup({})

        self.assertTrue(setup.impl.install_python311())

        executed = "\n".join(setup.commands)
        self.assertIn("mktemp -d", executed)
        self.assertIn("\napt-get update\n", f"\n{executed}\n")
        self.assertIn("apt-get install -y python3.12-venv", executed)
        self.assertNotIn("apt-get update &&", executed)
        self.assertNotIn("|| apt-get install", executed)

    def test_command_logging_redacts_url_credentials(self):
        setup = FakeLinuxSSHSetup({})

        redacted = setup.impl._redact_command_for_log(
            "git clone https://service-account:secret-token@gitlab.example/repo.git /opt/repo"
        )

        self.assertEqual(
            redacted,
            "git clone https://service-account:<redacted>@gitlab.example/repo.git /opt/repo",
        )
        self.assertNotIn("secret-token", redacted)


if __name__ == "__main__":
    unittest.main()
