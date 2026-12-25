"""Run 2: starts clean beside run 1, keeps its disk use bounded, agreed constants.

Run from `src/python`:

    PYTHONPATH=. uv run python -m unittest discover -s ../../tests
"""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import client


class TempRoot(unittest.TestCase):
    """client.py's data paths moved into a temporary project root."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for name, value in {
            "data_path": self.path,
            "RUN_MARKER_PATH": self.path("hidden/run_name.txt"),
            "DATAFILE_PATH": self.path("hidden/datafile.txt"),
        }.items():
            patch = mock.patch.object(client, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def path(self, rel):
        return os.path.join(self.root, rel)

    def write(self, rel, text="x"):
        os.makedirs(os.path.dirname(self.path(rel)), exist_ok=True)
        with open(self.path(rel), "w") as f:
            f.write(text)

    def read(self, rel):
        with open(self.path(rel)) as f:
            return f.read()

    def exists(self, rel):
        return os.path.exists(self.path(rel))


class StartRunTests(TempRoot):
    def run_1(self):
        self.write("nets/tz_85.pt", "net 85")
        self.write("log.npz", "log")
        self.write("hidden/trainer_state.pt", "state")
        self.write("hidden/datafile.txt", "old games")
        self.write("python_client_games/temp_games_1.bin", "games")

    def test_run_1_is_moved_aside_and_not_changed(self):
        self.run_1()
        client.start_run()
        self.assertEqual(self.read("runs/before_run2/nets/tz_85.pt"), "net 85")
        self.assertEqual(self.read("runs/before_run2/log.npz"), "log")
        self.assertEqual(
            self.read("runs/before_run2/hidden/trainer_state.pt"), "state"
        )
        self.assertEqual(self.read("runs/before_run2/hidden/datafile.txt"), "old games")
        # nothing of run 1 is left for run 2 to load
        for rel in ("nets", "log.npz", "hidden/datafile.txt", "hidden/trainer_state.pt"):
            self.assertFalse(self.exists(rel), rel)
        # game files stay where the old datafile.txt says they are
        self.assertEqual(self.read("python_client_games/temp_games_1.bin"), "games")

    def test_restarting_run_2_moves_nothing(self):
        self.run_1()
        client.start_run()
        self.write("nets/tz_3.pt", "run 2 net")
        self.write("hidden/trainer_state.pt", "run 2 state")
        client.start_run()
        self.assertEqual(self.read("nets/tz_3.pt"), "run 2 net")
        self.assertEqual(self.read("hidden/trainer_state.pt"), "run 2 state")

    def test_a_fresh_clone_needs_no_archive(self):
        os.makedirs(self.path("hidden"))
        os.makedirs(self.path("nets"))
        client.start_run()
        self.assertFalse(self.exists("runs"))
        self.assertTrue(self.exists("hidden/run_name.txt"))

    def test_an_interrupted_move_finishes_on_the_next_start(self):
        self.run_1()
        real = os.replace

        def locked(src, dst):
            if src.endswith("log.npz"):
                raise PermissionError("in use")
            real(src, dst)

        with mock.patch.object(client.os, "replace", locked):
            with self.assertRaises(SystemExit):
                client.start_run()
        client.start_run()
        self.assertEqual(self.read("runs/before_run2/nets/tz_85.pt"), "net 85")
        self.assertEqual(self.read("runs/before_run2/log.npz"), "log")
        self.assertTrue(self.exists("runs/before_run2/hidden/trainer_state.pt"))

    def test_an_existing_archive_is_never_overwritten(self):
        self.run_1()
        self.write("runs/before_run2/nets/tz_1.pt", "precious")
        with self.assertRaises(SystemExit):
            client.start_run()
        self.assertEqual(self.read("runs/before_run2/nets/tz_1.pt"), "precious")
        self.assertEqual(self.read("nets/tz_85.pt"), "net 85")


class NetThinningTests(TempRoot):
    def test_keeps_the_last_nets_and_every_tenth(self):
        self.write("nets/tz_7.pt", "accepted before this start")
        promoted = []
        for gen in range(8, 36):
            self.write(f"nets/tz_{gen}.pt")
            client.thin_accepted_nets(promoted, gen, self.path(f"nets/tz_{gen}.pt"))
        kept = sorted(int(n[3:-3]) for n in os.listdir(self.path("nets")))
        self.assertEqual(kept, [7, 10, 20] + list(range(26, 36)))


class ReplaySpaceTests(TempRoot):
    def setUp(self):
        super().setUp()
        self.bases = [self.path(f"python_client_games/g{i}") for i in range(5)]
        for i in range(5):
            for ext in ("bin", "off", "json"):
                self.write(f"python_client_games/g{i}.{ext}")
        self.write("hidden/datafile.txt", "\n".join(self.bases) + "\n")
        # the last two files are in the training window
        self.loopbuf = mock.Mock(
            files=[mock.Mock(**{"info.bin_path": b + ".bin"}) for b in self.bases[3:]]
        )

    def remaining(self):
        return [i for i in range(5) if self.exists(f"python_client_games/g{i}.bin")]

    def disk(self, free_gb):
        """Each deleted game file frees 1 GB."""

        def usage(_):
            freed = 5 - len(self.remaining())
            return mock.Mock(free=(free_gb + freed) * 10**9)

        return mock.patch.object(client.shutil, "disk_usage", usage)

    def test_nothing_is_deleted_while_there_is_space(self):
        with self.disk(client.MIN_FREE_DISK_GB):
            client.free_replay_space(self.loopbuf)
        self.assertEqual(self.remaining(), [0, 1, 2, 3, 4])

    def test_oldest_files_go_first_and_only_as_many_as_needed(self):
        with self.disk(client.MIN_FREE_DISK_GB - 2):
            client.free_replay_space(self.loopbuf)
        self.assertEqual(self.remaining(), [2, 3, 4])
        self.assertFalse(self.exists("python_client_games/g0.off"))
        self.assertFalse(self.exists("python_client_games/g0.json"))

    def test_the_training_window_is_never_deleted(self):
        with self.disk(0):
            client.free_replay_space(self.loopbuf)
        self.assertEqual(self.remaining(), [3, 4])

    def test_a_locked_file_does_not_block_the_rest(self):
        real_remove = os.remove

        def remove(path):
            if "g0." in str(path):
                raise PermissionError("in use")
            real_remove(path)

        with self.disk(client.MIN_FREE_DISK_GB - 2), mock.patch("os.remove", remove):
            client.free_replay_space(self.loopbuf)
        self.assertNotIn(1, self.remaining())
        self.assertIn(0, self.remaining())

    def test_space_is_freed_before_writing_and_a_failed_write_leaves_nothing(self):
        events = []

        def open_full_disk(path, mode="r", *args, **kwargs):
            f = real_open(path, mode, *args, **kwargs)
            if str(path).endswith(".off") and "w" in mode:
                f.close()
                events.append("write failed")
                raise OSError(28, "No space left on device")
            return f

        real_open = open
        message = {
            "purpose": {
                "JobSendData": [
                    {"BinFile": [1, 2, 3]},
                    {"OffFile": [1]},
                    {"MetaDataFile": list(b"{}")},
                ]
            }
        }
        before = self.remaining()
        with mock.patch.object(
            client, "free_replay_space", lambda buf: events.append("freed")
        ), mock.patch("builtins.open", open_full_disk):
            with self.assertRaises(OSError):
                client.extract_incoming_data_given_bytes(self.loopbuf, None, message)
        self.assertEqual(events, ["freed", "write failed"])
        games = os.listdir(client.data_path("python_client_games"))
        self.assertEqual([g for g in games if g.startswith("temp_games")], [])
        self.assertEqual(self.remaining(), before)


class NetRequestTests(unittest.TestCase):
    def sent(self, pending):
        sent = []
        with mock.patch.object(
            client, "send_model_from_path", lambda path, *_: sent.append(path)
        ):
            client.answer_net_request("accepted.pt", pending, "cpu", None)
        return sent

    def test_a_candidate_without_a_verdict_is_sent_again_last(self):
        self.assertEqual(self.sent("candidate.pt"), ["accepted.pt", "candidate.pt"])
        self.assertEqual(self.sent(None), ["accepted.pt"])


class SettingsTests(unittest.TestCase):
    def test_agreed_constants(self):
        self.assertEqual((client.NEW_NET_RES_BLOCKS, client.NEW_NET_HIDDEN), (16, 128))
        self.assertEqual(client.MIN_POSITIONS_PER_ROUND, 100_000)
        self.assertEqual(client.EMA_DECAY, 0.95)
        self.assertEqual(client.WEIGHT_DECAY, 1e-2)

    def test_lr_warms_up_then_drops(self):
        self.assertLess(client.lr_at_step(0), 1e-4)
        self.assertEqual(client.lr_at_step(1_000), 1e-3)
        self.assertAlmostEqual(client.lr_at_step(12_000), 3e-4)
        self.assertAlmostEqual(client.lr_at_step(24_000), 9e-5)

    def test_a_round_samples_each_position_0_3_times_in_several_steps(self):
        batch, steps = client.plan_round(client.round_target_samples(100_000), 16384)
        self.assertEqual((batch, steps), (4096, 7))


if __name__ == "__main__":
    unittest.main()
