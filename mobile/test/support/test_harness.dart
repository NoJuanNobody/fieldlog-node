import 'dart:io';

import 'package:fieldlog_mobile/crypto/identity.dart';
import 'package:fieldlog_mobile/settings/app_settings.dart';
import 'package:fieldlog_mobile/settings/settings_repository.dart';
import 'package:fieldlog_mobile/state/app_controller.dart';
import 'package:fieldlog_mobile/storage/cas_store.dart';
import 'package:fieldlog_mobile/sync/fieldlog_client.dart';
import 'package:fieldlog_mobile/sync/sync_engine.dart';
import 'package:http/http.dart' as http;

class TestHarness {
  TestHarness({
    required this.dir,
    required this.identity,
    required this.store,
    required this.controller,
  });

  final Directory dir;
  final NodeIdentity identity;
  final CasStore store;
  final AppController controller;

  static Future<TestHarness> create({
    AppSettings? settings,
    http.Client? httpClient,
    String nodeBaseUrl = '',
  }) async {
    final dir = await Directory.systemTemp.createTemp('fieldlog_mobile_');
    final identity = await NodeIdentity.generate();
    final store = await CasStore.open(dir, identity);
    final repo = MemorySettingsRepository(
      settings ?? AppSettings(nodeBaseUrl: nodeBaseUrl, autoSync: false),
    );
    late final AppController controller;
    final syncEngine = SyncEngine(
      store: store,
      stateFile: syncStateFileFor(dir),
      clientFactory: () => FieldLogClient(
        baseUrl: controller.settings.normalizedNodeBaseUrl.isEmpty
            ? 'http://fieldlog.test'
            : controller.settings.normalizedNodeBaseUrl,
        token: controller.settings.nodeToken,
        httpClient: httpClient,
      ),
    );
    controller = AppController(
      identity: identity,
      store: store,
      settingsRepository: repo,
      syncEngine: syncEngine,
    );
    await controller.bootstrap(enableBackgroundSync: false, prepareVoice: false);
    return TestHarness(
      dir: dir,
      identity: identity,
      store: store,
      controller: controller,
    );
  }

  Future<void> dispose() async {
    controller.dispose();
    if (await dir.exists()) {
      await dir.delete(recursive: true);
    }
  }
}
