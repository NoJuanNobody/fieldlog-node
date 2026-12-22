import 'package:material_ui/material_ui.dart';

import '../state/app_controller.dart';
import '../theme/fieldlog_theme.dart';
import 'record_screen.dart';
import 'settings_screen.dart';
import 'vault_screen.dart';
import 'voice_screen.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key, required this.controller});

  final AppController controller;

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: controller,
      builder: (context, _) {
        return Scaffold(
          body: SafeArea(
            child: Stack(
              children: [
                const _FieldBackdrop(),
                Padding(
                  padding: const EdgeInsets.fromLTRB(20, 12, 20, 24),
                  child: Column(
                    children: [
                      Row(
                        children: [
                          _StatusPill(
                            nodeId: controller.shortNodeId,
                            syncLabel: controller.syncLabel,
                          ),
                          const Spacer(),
                          IconButton(
                            key: const Key('settings-gear'),
                            tooltip: 'Settings',
                            onPressed: () {
                              Navigator.of(context).push(
                                MaterialPageRoute<void>(
                                  builder: (_) => SettingsScreen(controller: controller),
                                ),
                              );
                            },
                            icon: const Icon(Icons.settings_outlined),
                            color: FieldLogColors.muted,
                          ),
                        ],
                      ),
                      if (controller.recovered.isNotEmpty)
                        _RecoveryBanner(controller: controller),
                      const Spacer(),
                      Image.asset(
                        'assets/signal-bloom.png',
                        width: 92,
                        height: 92,
                      ),
                      const SizedBox(height: 18),
                      const Text(
                        'FIELDLOG',
                        style: TextStyle(
                          letterSpacing: 6,
                          fontWeight: FontWeight.w600,
                          color: FieldLogColors.text,
                        ),
                      ),
                      const Spacer(),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                        children: [
                          _RoundControl(
                            key: const Key('vault-button'),
                            label: 'Vault',
                            icon: Icons.grid_view_rounded,
                            color: FieldLogColors.emerald,
                            badge: controller.entries.isNotEmpty,
                            onTap: () {
                              Navigator.of(context).push(
                                MaterialPageRoute<void>(
                                  builder: (_) => VaultScreen(controller: controller),
                                ),
                              );
                            },
                          ),
                          _RoundControl(
                            key: const Key('record-button'),
                            label: 'Record Field Log',
                            icon: Icons.fiber_manual_record,
                            color: FieldLogColors.crimson,
                            large: true,
                            onTap: () {
                              Navigator.of(context).push(
                                MaterialPageRoute<void>(
                                  builder: (_) => RecordScreen(controller: controller),
                                ),
                              );
                            },
                          ),
                          _RoundControl(
                            key: const Key('voice-button'),
                            label: 'Talk to AI',
                            icon: Icons.mic_none_rounded,
                            color: FieldLogColors.violet,
                            onTap: () {
                              Navigator.of(context).push(
                                MaterialPageRoute<void>(
                                  builder: (_) => VoiceScreen(controller: controller),
                                ),
                              );
                            },
                          ),
                        ],
                      ),
                      const SizedBox(height: 28),
                    ],
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _FieldBackdrop extends StatelessWidget {
  const _FieldBackdrop();

  @override
  Widget build(BuildContext context) {
    return const DecoratedBox(
      decoration: BoxDecoration(
        gradient: RadialGradient(
          center: Alignment(0, -0.2),
          radius: 1.1,
          colors: [Color(0xFF131917), FieldLogColors.bg],
        ),
      ),
      child: SizedBox.expand(),
    );
  }
}

class _StatusPill extends StatelessWidget {
  const _StatusPill({required this.nodeId, required this.syncLabel});

  final String nodeId;
  final String syncLabel;

  @override
  Widget build(BuildContext context) {
    return Container(
      key: const Key('status-pill'),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: FieldLogColors.glass,
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: FieldLogColors.line),
      ),
      child: Text(
        '$nodeId  ·  $syncLabel',
        style: const TextStyle(
          color: FieldLogColors.muted,
          fontSize: 12,
          letterSpacing: 0.3,
        ),
      ),
    );
  }
}

class _RoundControl extends StatelessWidget {
  const _RoundControl({
    super.key,
    required this.label,
    required this.icon,
    required this.color,
    required this.onTap,
    this.large = false,
    this.badge = false,
  });

  final String label;
  final IconData icon;
  final Color color;
  final VoidCallback onTap;
  final bool large;
  final bool badge;

  @override
  Widget build(BuildContext context) {
    final size = large ? 92.0 : 74.0;
    return Column(
      children: [
        Stack(
          clipBehavior: Clip.none,
          children: [
            Material(
              color: const Color(0xFF0C100E),
              shape: const CircleBorder(),
              child: InkWell(
                customBorder: const CircleBorder(),
                onTap: onTap,
                child: Container(
                  width: size,
                  height: size,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    border: Border.all(color: color.withValues(alpha: 0.7), width: 1.6),
                  ),
                  child: Icon(icon, color: color, size: large ? 36 : 28),
                ),
              ),
            ),
            if (badge)
              Positioned(
                right: 4,
                top: 4,
                child: Container(
                  width: 10,
                  height: 10,
                  decoration: const BoxDecoration(
                    color: FieldLogColors.emerald,
                    shape: BoxShape.circle,
                  ),
                ),
              ),
          ],
        ),
        const SizedBox(height: 10),
        SizedBox(
          width: 96,
          child: Text(
            label,
            textAlign: TextAlign.center,
            style: const TextStyle(color: FieldLogColors.muted, fontSize: 12),
          ),
        ),
      ],
    );
  }
}

class _RecoveryBanner extends StatelessWidget {
  const _RecoveryBanner({required this.controller});

  final AppController controller;

  @override
  Widget build(BuildContext context) {
    final entry = controller.recovered.first;
    return Container(
      key: const Key('recovery-banner'),
      margin: const EdgeInsets.only(top: 16),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: FieldLogColors.panel,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: FieldLogColors.amber.withValues(alpha: 0.5)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Recovered an unfinished field log',
            style: TextStyle(color: FieldLogColors.text, fontWeight: FontWeight.w600),
          ),
          const SizedBox(height: 6),
          Text(
            '${entry.chunks.length} chunks · ${entry.totalDurationMs} ms kept after restart',
            style: const TextStyle(color: FieldLogColors.muted, fontSize: 12),
          ),
          const SizedBox(height: 10),
          Row(
            children: [
              TextButton(
                key: const Key('recovery-finalize'),
                onPressed: () => controller.finalizeRecovered(entry.entryId),
                child: const Text('Keep'),
              ),
              TextButton(
                key: const Key('recovery-discard'),
                onPressed: () => controller.discardRecovered(entry.entryId),
                child: const Text('Discard'),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
