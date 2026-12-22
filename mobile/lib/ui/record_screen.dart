import 'dart:async';

import 'package:camera/camera.dart';
import 'package:material_ui/material_ui.dart';
import 'package:permission_handler/permission_handler.dart';

import '../recording/recording_session.dart';
import '../state/app_controller.dart';
import '../theme/fieldlog_theme.dart';

class RecordScreen extends StatefulWidget {
  const RecordScreen({super.key, required this.controller});

  final AppController controller;

  @override
  State<RecordScreen> createState() => _RecordScreenState();
}

class _RecordScreenState extends State<RecordScreen> {
  RecordingSession? _session;
  StreamSubscription<RecordingProgress>? _sub;
  RecordingProgress? _progress;
  String? _error;
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    _prepare();
  }

  Future<void> _prepare() async {
    final camera = await Permission.camera.request();
    final mic = await Permission.microphone.request();
    if (!camera.isGranted || !mic.isGranted) {
      setState(() => _error = 'Camera and microphone permission are required.');
      return;
    }
    final session = RecordingSession(
      store: widget.controller.store,
      chunkDuration: Duration(milliseconds: widget.controller.settings.chunkDurationMs),
      ownerEmail: widget.controller.settings.ownerEmail,
    );
    try {
      await session.initializeCamera();
      _sub = session.progress.listen((progress) {
        if (mounted) setState(() => _progress = progress);
      });
      setState(() => _session = session);
    } catch (error) {
      await session.dispose();
      setState(() => _error = error.toString());
    }
  }

  Future<void> _toggle() async {
    final session = _session;
    if (session == null || _busy) return;
    setState(() => _busy = true);
    try {
      if (session.isRecording) {
        await session.stopAndFinalize();
        await widget.controller.onEntryFinalized();
        if (mounted) Navigator.of(context).pop();
      } else {
        await session.start();
      }
    } catch (error) {
      setState(() => _error = error.toString());
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  void dispose() {
    _sub?.cancel();
    _session?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final camera = _session?.camera;
    final recording = _session?.isRecording ?? false;
    final elapsed = _progress?.elapsed ?? Duration.zero;
    final chunks = _progress?.chunkCount ?? 0;
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: [
          if (camera != null && camera.value.isInitialized)
            CameraPreview(camera)
          else
            Center(
              child: Text(
                _error ?? 'Preparing camera…',
                style: const TextStyle(color: FieldLogColors.text),
                textAlign: TextAlign.center,
              ),
            ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                children: [
                  Row(
                    children: [
                      IconButton(
                        onPressed: recording ? null : () => Navigator.pop(context),
                        icon: const Icon(Icons.close, color: Colors.white),
                      ),
                      const Spacer(),
                      Container(
                        key: const Key('record-hud'),
                        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                        decoration: BoxDecoration(
                          color: Colors.black54,
                          borderRadius: BorderRadius.circular(999),
                        ),
                        child: Text(
                          '${_format(elapsed)}   ·   $chunks chunks',
                          style: const TextStyle(color: Colors.white),
                        ),
                      ),
                    ],
                  ),
                  const Spacer(),
                  if (_error != null)
                    Padding(
                      padding: const EdgeInsets.only(bottom: 12),
                      child: Text(_error!, style: const TextStyle(color: FieldLogColors.crimson)),
                    ),
                  GestureDetector(
                    key: const Key('record-toggle'),
                    onTap: _toggle,
                    child: Container(
                      width: 84,
                      height: 84,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color: recording ? FieldLogColors.crimson : Colors.white,
                        border: Border.all(color: Colors.white, width: 4),
                      ),
                      child: Icon(
                        recording ? Icons.stop : Icons.fiber_manual_record,
                        color: recording ? Colors.white : FieldLogColors.crimson,
                        size: 36,
                      ),
                    ),
                  ),
                  const SizedBox(height: 12),
                  Text(
                    recording ? 'Tap to finalize' : 'Tap to record',
                    style: const TextStyle(color: Colors.white70),
                  ),
                  const SizedBox(height: 18),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  String _format(Duration duration) {
    final minutes = duration.inMinutes.remainder(60).toString().padLeft(2, '0');
    final seconds = duration.inSeconds.remainder(60).toString().padLeft(2, '0');
    return '$minutes:$seconds';
  }
}
