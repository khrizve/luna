"""Unit tests for dynamic desktop app discovery, matching, launching, and tools."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from luna_core.brain.registry import ToolRegistry
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools
from luna_core.tools.apps import (
    DesktopApp,
    clean_exec_command,
    discover_desktop_apps,
    find_app,
    launch_app_by_query,
    parse_desktop_file,
)


def _write_desktop(directory: str, filename: str, content: str) -> str:
    path = os.path.join(directory, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


class TestApps(unittest.TestCase):
    def test_clean_exec_command(self):
        self.assertEqual(
            clean_exec_command('"/opt/My App/bin/app" --open %u --flag %%literal %F'),
            ["/opt/My App/bin/app", "--open", "--flag", "%literal"],
        )
        self.assertEqual(clean_exec_command("code --new-window %F"), ["code", "--new-window"])
        self.assertEqual(clean_exec_command(""), [])

    def test_parse_desktop_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = _write_desktop(
                tmp,
                "custom.desktop",
                """[Desktop Entry]
Type=Application
Name=Visual Studio Code
Name[fr]=Code Visual Studio
GenericName=Code Editor
Comment=Edit code
Keywords=ide;programming;vscode;
Exec=/usr/bin/code %F
Terminal=false

[Desktop Action new-window]
Name=New Window
Exec=/usr/bin/code --new-window
""",
            )
            app = parse_desktop_file(valid)
            self.assertIsNotNone(app)
            self.assertEqual(app.name, "Visual Studio Code")
            self.assertEqual(app.exec_cmd, "/usr/bin/code %F")
            self.assertEqual(app.generic_name, "Code Editor")
            self.assertEqual(app.keywords, ("ide", "programming", "vscode"))
            self.assertFalse(app.terminal)

            hidden = _write_desktop(
                tmp,
                "hidden.desktop",
                "[Desktop Entry]\nType=Application\nName=Hidden\nExec=h\nNoDisplay=true\n",
            )
            self.assertIsNone(parse_desktop_file(hidden))

            marked_hidden = _write_desktop(
                tmp,
                "h2.desktop",
                "[Desktop Entry]\nType=Application\nName=H2\nExec=h\nHidden=true\n",
            )
            self.assertIsNone(parse_desktop_file(marked_hidden))

            link = _write_desktop(
                tmp,
                "link.desktop",
                "[Desktop Entry]\nType=Link\nName=Site\nURL=https://example.com\n",
            )
            self.assertIsNone(parse_desktop_file(link))

    def test_discover_desktop_apps_override_and_sort(self):
        with tempfile.TemporaryDirectory() as user_dir, tempfile.TemporaryDirectory() as sys_dir:
            _write_desktop(
                user_dir,
                "editor.desktop",
                "[Desktop Entry]\nType=Application\nName=Zeta Editor\nExec=/user/zeta\n",
            )
            _write_desktop(
                sys_dir,
                "editor.desktop",
                "[Desktop Entry]\nType=Application\nName=System Editor\nExec=/sys/editor\n",
            )
            _write_desktop(
                sys_dir,
                "alpha.desktop",
                "[Desktop Entry]\nType=Application\nName=Alpha App\nExec=/sys/alpha\n",
            )

            apps = discover_desktop_apps([user_dir, sys_dir])
            self.assertEqual([a.name for a in apps], ["Alpha App", "Zeta Editor"])
            self.assertEqual(apps[1].exec_cmd, "/user/zeta")

    def test_find_app_matching_tiers(self):
        apps = [
            DesktopApp(
                name="Visual Studio Code",
                exec_cmd="/usr/bin/code %F",
                desktop_id="com.microsoft.VSCode.desktop",
                generic_name="Code Editor",
                keywords=("ide", "programming"),
            ),
            DesktopApp(
                name="Discord",
                exec_cmd="/usr/bin/discord",
                desktop_id="discord.desktop",
                generic_name="Chat Client",
                keywords=("voice", "messaging"),
            ),
            DesktopApp(
                name="OBS Studio",
                exec_cmd="/usr/bin/obs",
                desktop_id="com.obsproject.Studio.desktop",
                generic_name="Streaming",
                keywords=("recording", "video"),
            ),
        ]
        self.assertEqual(find_app("Discord", apps).name, "Discord")
        self.assertEqual(find_app("vscode", apps).name, "Visual Studio Code")
        self.assertEqual(find_app("obs", apps).name, "OBS Studio")
        self.assertEqual(find_app("recording", apps).name, "OBS Studio")
        self.assertEqual(find_app("discrd", apps).name, "Discord")
        self.assertIsNone(find_app("totallynonexistentappxyz", apps))

        # Websites must never match desktop apps even if listed in Keywords (e.g. Shotwell)
        shotwell = [
            DesktopApp(
                name="Shotwell",
                exec_cmd="shotwell %U",
                desktop_id="org.gnome.Shotwell.desktop",
                keywords=("photo", "youtube", "flickr"),
            )
        ]
        self.assertIsNone(find_app("YouTube", shotwell))
        self.assertIsNone(find_app("github.com", shotwell))
        ok_yt, msg_yt = launch_app_by_query("youtube", apps=shotwell)
        self.assertFalse(ok_yt)
        self.assertIn("website", msg_yt.lower())

    def test_launch_app_by_query(self):
        messages: list[tuple[str, str]] = []
        cb = UICallbacks(append_message=lambda role, text: messages.append((role, text)))
        apps = [
            DesktopApp(
                name="My Tool",
                exec_cmd="/usr/bin/mytool %u",
                desktop_id="mytool.desktop",
                terminal=True,
            ),
        ]
        with patch("luna_core.tools.apps.platform.system", return_value="Linux"):
            with patch("luna_core.tools.apps.shutil.which", return_value="/usr/bin/x-terminal-emulator"):
                with patch("luna_core.tools.apps.subprocess.Popen") as mock_popen:
                    ok, name = launch_app_by_query("My Tool", callbacks=cb, apps=apps)
                    self.assertTrue(ok)
                    self.assertEqual(name, "My Tool")
                    mock_popen.assert_called_once()
                    args = mock_popen.call_args.args[0]
                    self.assertEqual(args, ["/usr/bin/x-terminal-emulator", "-e", "/usr/bin/mytool"])

        with patch("luna_core.tools.apps.shutil.which", return_value=None):
            ok2, msg2 = launch_app_by_query("nonexistent_app_xyz", callbacks=cb, apps=apps)
            self.assertFalse(ok2)
            self.assertIn("nonexistent_app_xyz", msg2)

    def test_system_app_tools_registered(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                data_dir=os.path.join(tmp, "data"),
                models_dir=os.path.join(tmp, "models"),
                voices_dir=os.path.join(tmp, "voices"),
                faces_dir=os.path.join(tmp, "faces"),
                load_bootstrap=False,
            )
            ctx = AppContext(cfg, DataStores(cfg), UICallbacks())
            reg = ToolRegistry()
            register_builtin_tools(reg, ctx)

            sample_apps = [
                DesktopApp(name="Firefox", exec_cmd="firefox %u", desktop_id="firefox.desktop", generic_name="Web Browser"),
                DesktopApp(name="Blender", exec_cmd="blender", desktop_id="blender.desktop", generic_name="3D Modeler"),
            ]
            with patch("luna_core.tools.system.discover_desktop_apps", return_value=sample_apps):
                res_list = reg.execute("list_installed_apps", {"query": "blend"})
                self.assertTrue(res_list["ok"])
                self.assertEqual(res_list["result"]["count"], 1)
                self.assertEqual(res_list["result"]["apps"][0]["name"], "Blender")

            with patch("luna_core.tools.system.launch_app_by_query", return_value=(True, "Blender")) as mock_launch:
                res_open = reg.execute("open_app", {"name": "Blender"})
                self.assertTrue(res_open["ok"])
                self.assertEqual(res_open["result"], {"opened": True, "app": "Blender"})
                mock_launch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
