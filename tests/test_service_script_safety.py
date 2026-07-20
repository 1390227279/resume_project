import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ServiceScriptSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.start_script = (PROJECT_ROOT / "scripts" / "start_all.sh").read_text(
            encoding="utf-8"
        )
        cls.stop_script = (
            PROJECT_ROOT / "scripts" / "stop_engines.sh"
        ).read_text(encoding="utf-8")

    def test_start_never_kills_an_existing_port_owner(self):
        self.assertNotIn("fuser -k", self.start_script)
        self.assertIn("本脚本不会结束该进程", self.start_script)

    def test_start_refuses_to_compete_for_gpu_memory(self):
        self.assertIn("--query-compute-apps=pid,process_name,used_memory", self.start_script)
        self.assertIn("本脚本不会启动模型", self.start_script)

    def test_start_waits_for_each_service_readiness(self):
        self.assertIn("wait_http_200", self.start_script)
        self.assertIn("8001/openapi.json", self.start_script)
        self.assertIn("8002/openapi.json", self.start_script)
        self.assertIn("8000/api/v1/system/health", self.start_script)

    def test_stop_only_accepts_owned_project_processes(self):
        self.assertNotIn("fuser", self.stop_script)
        self.assertIn('/proc/$pid/cwd', self.stop_script)
        self.assertIn("command_marker", self.stop_script)
        self.assertIn("不属于当前项目", self.stop_script)

    def test_stop_does_not_stop_shared_ollama(self):
        self.assertNotIn("docker stop", self.stop_script)
        self.assertIn("停止脚本不会关闭该共享容器", self.stop_script)


if __name__ == "__main__":
    unittest.main()
