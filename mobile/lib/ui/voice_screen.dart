import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:permission_handler/permission_handler.dart';

import '../state/app_controller.dart';
import '../theme/fieldlog_theme.dart';
import '../voice/voice_companion.dart';

class VoiceScreen extends StatefulWidget {
  const VoiceScreen({super.key, required this.controller});

  final AppController controller;

  @override
  State<VoiceScreen> createState() => _VoiceScreenState();
}

class _VoiceScreenState extends State<VoiceScreen> {
  bool _handsFree = false;
  bool _holding = false;
  bool _busy = false;
  Future<void>? _startFuture;
  String _status = 'Hold to talk';
  String _transcript = '';
  String _reply = '';

  VoiceCompanion get _voice => widget.controller.voice;

  bool get _preferNode {
    final settings = widget.controller.settings;
    return settings.hasNode && !settings.voiceStandalonePreferred;
  }

  Future<void> _ensureMic() async {
    final mic = await Permission.microphone.request();
    if (!mic.isGranted) {
      throw StateError('Microphone permission is required');
    }
    if (!_preferNode && Platform.isIOS) {
      final speech = await Permission.speech.request();
      if (!speech.isGranted) {
        throw StateError('Speech recognition permission is required');
      }
    }
  }

  Future<void> _startTalk() async {
    if (_busy || _holding) return;
    final start = _startTalkBody();
    _startFuture = start;
    await start;
  }

  Future<void> _startTalkBody() async {
    try {
      await _ensureMic();
      if (!mounted) return;
      setState(() {
        _holding = true;
        _status = 'Listening';
      });
      if (_preferNode) {
        final started = await _voice.startNodeCapture();
        if (!started) throw StateError('Microphone unavailable');
      } else {
        await _voice.beginStandaloneListen();
      }
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _holding = false;
        _status = error.toString();
      });
    }
  }

  Future<void> _endTalk() async {
    await _startFuture;
    if (!_holding || _busy) return;
    setState(() {
      _holding = false;
      _busy = true;
      _status = 'Thinking';
    });
    try {
      if (_preferNode) {
        final bytes = await _voice.stopNodeCapture();
        if (bytes == null || bytes.isEmpty) {
          setState(() => _status = 'No audio captured');
          return;
        }
        final result = await _voice.runNodeTurn(
          settings: widget.controller.settings,
          wavBytes: bytes,
        );
        setState(() {
          _reply = result.replyText;
          _status = 'Hold to talk';
        });
      } else {
        final transcript = await _voice.finishStandaloneListen();
        final result = await _voice.runStandaloneTurn(
          settings: widget.controller.settings,
          transcript: transcript,
        );
        setState(() {
          _transcript = result.userText;
          _reply = result.replyText;
          _status = result.mode == VoiceMode.offline ? 'Offline' : 'Hold to talk';
        });
      }
    } catch (error) {
      setState(() => _status = error.toString());
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _handsFreeTurn() async {
    if (!_handsFree || _busy) return;
    await _startTalk();
    if (_preferNode) {
      await Future<void>.delayed(const Duration(seconds: 4));
    } else {
      await _voice.waitForStandaloneListen();
    }
    await _endTalk();
    if (_handsFree && mounted) {
      await Future<void>.delayed(const Duration(milliseconds: 400));
      await _handsFreeTurn();
    }
  }

  @override
  Widget build(BuildContext context) {
    final settings = widget.controller.settings;
    final route = _preferNode
        ? 'Paired node'
        : settings.hasLlmKey
            ? 'On-device speech + API'
            : 'Offline graceful';
    return Scaffold(
      appBar: AppBar(
        title: const Text('Talk to AI'),
        actions: [
          IconButton(
            key: const Key('voice-reset'),
            tooltip: 'New session',
            onPressed: () async {
              await _voice.reset(settings);
              setState(() {
                _transcript = '';
                _reply = '';
                _status = 'Session cleared';
              });
            },
            icon: const Icon(Icons.refresh),
          ),
        ],
      ),
      body: Padding(
        padding: const EdgeInsets.all(20),
        child: Column(
          children: [
            Container(
              key: const Key('voice-route'),
              width: double.infinity,
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: FieldLogColors.panel,
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: FieldLogColors.line),
              ),
              child: Text(
                route,
                style: const TextStyle(color: FieldLogColors.muted),
              ),
            ),
            const SizedBox(height: 16),
            SwitchListTile(
              key: const Key('hands-free-toggle'),
              title: const Text('Hands-free'),
              value: _handsFree,
              onChanged: (value) async {
                setState(() => _handsFree = value);
                if (value) await _handsFreeTurn();
              },
            ),
            const Spacer(),
            Text(
              _status,
              key: const Key('voice-status'),
              style: const TextStyle(color: FieldLogColors.text, fontSize: 18),
            ),
            const SizedBox(height: 18),
            GestureDetector(
              key: const Key('push-to-talk'),
              onTapDown: (_) => _startTalk(),
              onTapUp: (_) => _endTalk(),
              onTapCancel: _endTalk,
              child: Container(
                width: 120,
                height: 120,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: _holding ? FieldLogColors.violet : FieldLogColors.panel,
                  border: Border.all(color: FieldLogColors.violet, width: 2),
                ),
                child: const Icon(Icons.mic, size: 42, color: FieldLogColors.text),
              ),
            ),
            const Spacer(),
            Align(
              alignment: Alignment.centerLeft,
              child: Text(
                _transcript.isEmpty ? ' ' : _transcript,
                key: const Key('voice-transcript'),
                style: const TextStyle(color: FieldLogColors.muted),
              ),
            ),
            const SizedBox(height: 8),
            Align(
              alignment: Alignment.centerLeft,
              child: Text(
                _reply.isEmpty ? ' ' : _reply,
                key: const Key('voice-reply'),
                style: const TextStyle(color: FieldLogColors.text, height: 1.4),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
