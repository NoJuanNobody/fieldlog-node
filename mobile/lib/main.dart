import 'package:flutter/widgets.dart';
import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

import 'app.dart';
import 'state/app_controller.dart';
import 'storage/cas_store.dart';
import 'storage/identity_store.dart';
import 'settings/settings_repository.dart';
import 'sync/fieldlog_client.dart';
import 'sync/sync_engine.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final documents = await getApplicationDocumentsDirectory();
  final dataDir = await ensureDataDir(documents);
  final identity = await IdentityStore(fallbackDir: dataDir).loadOrCreate();
  final store = await CasStore.open(dataDir, identity);
  final settingsRepository = PersistentSettingsRepository();
  late final AppController controller;
  final syncEngine = SyncEngine(
    store: store,
    stateFile: syncStateFileFor(dataDir),
    clientFactory: () => FieldLogClient(
      baseUrl: controller.settings.normalizedNodeBaseUrl,
      token: controller.settings.nodeToken,
    ),
  );
  controller = AppController(
    identity: identity,
    store: store,
    settingsRepository: settingsRepository,
    syncEngine: syncEngine,
  );
  await controller.bootstrap();
  runApp(FieldLogApp(controller: controller));
}
