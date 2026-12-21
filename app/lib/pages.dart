// Ilma AI — Projects, History আর Settings ট্যাব

import 'package:material_ui/material_ui.dart';

import 'app_state.dart';
import 'home_screen.dart';
import 'preview_screen.dart';
import 'project.dart';
import 'theme.dart';
import 'widgets.dart';

/// প্রতিটা ট্যাবের ওপরের শিরোনাম
class PageHeader extends StatelessWidget {
  const PageHeader({
    super.key,
    required this.title,
    required this.subtitle,
    this.action,
  });

  final String title, subtitle;
  final Widget? action;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    return Padding(
      padding: const EdgeInsets.only(bottom: 18),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.end,
        children: [
          IconButton(
            tooltip: 'Open menu',
            icon: Icon(Icons.menu_rounded, color: c.text),
            onPressed: () => Scaffold.of(context).openDrawer(),
          ),
          const SizedBox(width: 4),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: TextStyle(
                    fontSize: 28,
                    fontWeight: FontWeight.w800,
                    color: c.text,
                    letterSpacing: -0.5,
                  ),
                ),
                Text(subtitle, style: TextStyle(color: c.muted)),
              ],
            ),
          ),
          ?action,
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
class ProjectsPage extends StatelessWidget {
  const ProjectsPage({super.key, required this.app});

  final AppState app;

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final projects = app.projects;
    return SafeArea(
      bottom: false,
      child: ListView(
        padding: const EdgeInsets.fromLTRB(12, 12, 16, 130),
        children: [
          PageHeader(
            title: 'Projects',
            subtitle: 'Everything you built in Ilma Code.',
            action: IconButton.filled(
              tooltip: 'New project',
              style: IconButton.styleFrom(backgroundColor: c.accent),
              icon: const Icon(Icons.add_rounded, color: Colors.white),
              onPressed: () => app.openChat('code'),
            ),
          ),
          if (projects.isEmpty)
            CzCard(
              padding: const EdgeInsets.all(28),
              child: Column(
                children: [
                  Image.asset('assets/code3d.webp', width: 96, height: 96),
                  const SizedBox(height: 10),
                  Text(
                    'No projects yet',
                    style: TextStyle(
                      fontSize: 19,
                      fontWeight: FontWeight.w700,
                      color: c.text,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    'Describe an app or website in Ilma Code and it will appear here.',
                    textAlign: TextAlign.center,
                    style: TextStyle(color: c.muted),
                  ),
                  const SizedBox(height: 16),
                  CzButton(
                    label: 'Start Coding',
                    icon: Icons.code_rounded,
                    onPressed: () => app.openChat('code'),
                  ),
                ],
              ),
            )
          else
            for (final p in projects) ...[
              Builder(
                builder: (context) {
                  final files = mergeFiles(p.messages);
                  final preview = buildPreview(files);
                  final names = files.keys.toList();
                  return CzCard(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Row(
                          children: [
                            const GlossyIcon(
                              Icons.folder_rounded,
                              from: Color(0xFFF0ABFC),
                              to: Color(0xFFA855F7),
                              size: 40,
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    p.title,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      fontSize: 16,
                                      fontWeight: FontWeight.w700,
                                      color: c.text,
                                    ),
                                  ),
                                  Text(
                                    '${files.length} files · ${timeAgo(p.updatedAt)}',
                                    style: TextStyle(
                                      fontSize: 12.5,
                                      color: c.muted,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 12),
                        Wrap(
                          spacing: 6,
                          runSpacing: 6,
                          children: [
                            for (final f in names.take(4))
                              Container(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 8,
                                  vertical: 3,
                                ),
                                decoration: BoxDecoration(
                                  color: c.panel2,
                                  borderRadius: BorderRadius.circular(8),
                                  border: Border.all(color: c.border),
                                ),
                                child: Text(
                                  f,
                                  style: TextStyle(
                                    fontFamily: 'monospace',
                                    fontSize: 11.5,
                                    color: c.muted,
                                  ),
                                ),
                              ),
                            if (names.length > 4)
                              Text(
                                '+${names.length - 4}',
                                style: TextStyle(color: c.muted, fontSize: 12),
                              ),
                          ],
                        ),
                        const SizedBox(height: 14),
                        Row(
                          children: [
                            Expanded(
                              child: CzButton(
                                label: 'Open',
                                icon: Icons.code_rounded,
                                outline: true,
                                height: 40,
                                pill: false,
                                onPressed: () => app.openChat('code', p.id),
                              ),
                            ),
                            if (preview != null) ...[
                              const SizedBox(width: 10),
                              Expanded(
                                child: CzButton(
                                  label: 'Run',
                                  icon: Icons.play_arrow_rounded,
                                  height: 40,
                                  pill: false,
                                  onPressed: () => Navigator.of(context).push(
                                    MaterialPageRoute<void>(
                                      builder: (_) => PreviewScreen(
                                        html: preview,
                                        title: p.title,
                                      ),
                                    ),
                                  ),
                                ),
                              ),
                            ],
                          ],
                        ),
                      ],
                    ),
                  );
                },
              ),
              const SizedBox(height: 12),
            ],
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
class HistoryPage extends StatefulWidget {
  const HistoryPage({super.key, required this.app});

  final AppState app;

  @override
  State<HistoryPage> createState() => _HistoryPageState();
}

class _HistoryPageState extends State<HistoryPage> {
  String _filter = 'all';
  String _query = '';

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final app = widget.app;
    final q = _query.toLowerCase();
    final items = app.chats.where((x) {
      if (_filter != 'all' && x.mode != _filter) return false;
      if (q.isEmpty) return true;
      return x.title.toLowerCase().contains(q) ||
          x.messages.any((m) => m.content.toLowerCase().contains(q));
    }).toList();

    return SafeArea(
      bottom: false,
      child: ListView(
        padding: const EdgeInsets.fromLTRB(12, 12, 16, 130),
        children: [
          const PageHeader(
            title: 'History',
            subtitle: 'All your conversations, in one place.',
          ),
          Padding(
            padding: const EdgeInsets.only(left: 4),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Container(
                  height: 50,
                  padding: const EdgeInsets.symmetric(horizontal: 14),
                  decoration: BoxDecoration(
                    color: c.panel,
                    borderRadius: BorderRadius.circular(16),
                    border: Border.all(color: c.border),
                  ),
                  child: Row(
                    children: [
                      Icon(Icons.search_rounded, color: c.muted),
                      const SizedBox(width: 10),
                      Expanded(
                        child: TextField(
                          onChanged: (v) => setState(() => _query = v),
                          style: TextStyle(color: c.text),
                          decoration: InputDecoration(
                            hintText: 'Search your chats…',
                            hintStyle: TextStyle(color: c.muted),
                            border: InputBorder.none,
                            isDense: true,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 12),
                Row(
                  children: [
                    for (final (id, label) in const [
                      ('all', 'All'),
                      ('chat', 'Chat'),
                      ('code', 'Code'),
                    ]) ...[
                      GestureDetector(
                        onTap: () => setState(() => _filter = id),
                        child: AnimatedContainer(
                          duration: const Duration(milliseconds: 150),
                          padding: const EdgeInsets.symmetric(
                            horizontal: 18,
                            vertical: 8,
                          ),
                          decoration: BoxDecoration(
                            gradient: _filter == id ? c.accentGrad : null,
                            color: _filter == id ? null : c.panel,
                            borderRadius: BorderRadius.circular(999),
                            border: Border.all(
                              color: _filter == id
                                  ? Colors.transparent
                                  : c.border,
                            ),
                          ),
                          child: Text(
                            label,
                            style: TextStyle(
                              fontWeight: FontWeight.w700,
                              color: _filter == id ? Colors.white : c.muted,
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                    ],
                  ],
                ),
                const SizedBox(height: 16),
                if (items.isEmpty)
                  Padding(
                    padding: const EdgeInsets.all(24),
                    child: Center(
                      child: Text(
                        q.isEmpty
                            ? 'No conversations yet.'
                            : 'Nothing matches your search.',
                        style: TextStyle(color: c.muted),
                      ),
                    ),
                  )
                else
                  for (final x in items) ...[
                    ActivityCard(
                      app: app,
                      chat: x,
                      onDelete: () => app.deleteChat(x),
                    ),
                    const SizedBox(height: 10),
                  ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
class SettingsPage extends StatefulWidget {
  const SettingsPage({super.key, required this.app});

  final AppState app;

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  late final _name = TextEditingController(text: widget.app.name);

  @override
  void dispose() {
    _name.dispose();
    super.dispose();
  }

  Future<void> _editServer() async {
    final ctrl = TextEditingController(text: widget.app.store.server);
    final url = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Server address'),
        content: TextField(
          controller: ctrl,
          keyboardType: TextInputType.url,
          autocorrect: false,
          decoration: const InputDecoration(
            hintText: 'https://your-domain.com',
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, ctrl.text),
            child: const Text('Save'),
          ),
        ],
      ),
    );
    ctrl.dispose();
    if (url != null && url.trim().isNotEmpty) await widget.app.setServer(url);
  }

  Future<void> _deleteAll() async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Delete all chats?'),
        content: const Text(
          "All chats and projects on this phone will be deleted. This can't be undone.",
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            style: FilledButton.styleFrom(backgroundColor: CzColors.err),
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('Delete'),
          ),
        ],
      ),
    );
    if (ok == true) await widget.app.deleteAll();
  }

  @override
  Widget build(BuildContext context) {
    final c = context.cz;
    final app = widget.app;
    Widget block(String title, List<Widget> children) => Padding(
      padding: const EdgeInsets.only(bottom: 14),
      child: CzCard(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              title,
              style: TextStyle(
                fontSize: 17,
                fontWeight: FontWeight.w700,
                color: c.text,
              ),
            ),
            const SizedBox(height: 12),
            ...children,
          ],
        ),
      ),
    );

    final h = app.health;
    final (statusText, statusColor) = h == null || h.status == 'error'
        ? ('Offline', CzColors.err)
        : h.status == 'ok'
        ? ('Online', CzColors.ok)
        : ('Starting', CzColors.warn);

    return SafeArea(
      bottom: false,
      child: ListView(
        padding: const EdgeInsets.fromLTRB(12, 12, 16, 130),
        children: [
          const PageHeader(title: 'Settings', subtitle: 'Make Ilma AI yours.'),
          Padding(
            padding: const EdgeInsets.only(left: 4),
            child: Column(
              children: [
                block('Profile', [
                  TextField(
                    controller: _name,
                    maxLength: 30,
                    onChanged: app.setName,
                    style: TextStyle(color: c.text),
                    decoration: InputDecoration(
                      labelText: 'Display name',
                      hintText: 'Your name',
                      counterText: '',
                      filled: true,
                      fillColor: c.panel2,
                      border: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(12),
                        borderSide: BorderSide(color: c.border),
                      ),
                      enabledBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(12),
                        borderSide: BorderSide(color: c.border),
                      ),
                    ),
                  ),
                ]),
                block('Appearance', [
                  Row(
                    children: [
                      for (final (t, label, colors) in const [
                        (
                          AppTheme.neo,
                          'Neo Dark',
                          [Color(0xFF12093A), Color(0xFF2A1170)],
                        ),
                        (
                          AppTheme.dark,
                          'Dark',
                          [Color(0xFF14161C), Color(0xFF1C2029)],
                        ),
                        (
                          AppTheme.light,
                          'Light',
                          [Color(0xFFF4F5FB), Color(0xFFFFFFFF)],
                        ),
                      ]) ...[
                        Expanded(
                          child: GestureDetector(
                            onTap: () => app.setTheme(t),
                            child: Semantics(
                              selected: app.theme == t,
                              button: true,
                              label: '$label theme',
                              child: Container(
                                padding: const EdgeInsets.all(6),
                                decoration: BoxDecoration(
                                  borderRadius: BorderRadius.circular(16),
                                  border: Border.all(
                                    color: app.theme == t ? c.accent : c.border,
                                    width: app.theme == t ? 2 : 1,
                                  ),
                                ),
                                child: Column(
                                  children: [
                                    Container(
                                      height: 56,
                                      decoration: BoxDecoration(
                                        gradient: LinearGradient(
                                          colors: colors,
                                        ),
                                        borderRadius: BorderRadius.circular(10),
                                        border: Border.all(color: c.border),
                                      ),
                                      alignment: Alignment.center,
                                      child: Container(
                                        width: 40,
                                        height: 8,
                                        decoration: BoxDecoration(
                                          gradient: t == AppTheme.neo
                                              ? const LinearGradient(
                                                  colors: [
                                                    Color(0xFF8B5CF6),
                                                    Color(0xFF4F6BFF),
                                                  ],
                                                )
                                              : null,
                                          color: t == AppTheme.neo
                                              ? null
                                              : (t == AppTheme.dark
                                                    ? const Color(0xFF343A4A)
                                                    : const Color(0xFFD9D3FF)),
                                          borderRadius: BorderRadius.circular(
                                            4,
                                          ),
                                        ),
                                      ),
                                    ),
                                    const SizedBox(height: 6),
                                    Text(
                                      label,
                                      style: TextStyle(
                                        fontSize: 13,
                                        fontWeight: FontWeight.w600,
                                        color: c.text,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          ),
                        ),
                        if (t != AppTheme.light) const SizedBox(width: 8),
                      ],
                    ],
                  ),
                ]),
                block('Default model', [
                  if (app.models.isEmpty)
                    Text(
                      'Connecting to the Ilma AI server…',
                      style: TextStyle(color: c.muted),
                    ),
                  RadioGroup<String>(
                    groupValue: app.selectedModel,
                    onChanged: (v) => v == null ? null : app.selectModel(v),
                    child: Column(
                      children: [
                        for (final m in app.models)
                          Padding(
                            padding: const EdgeInsets.only(bottom: 8),
                            child: Opacity(
                              opacity: m.status == 'off' ? 0.55 : 1,
                              child: Container(
                                decoration: BoxDecoration(
                                  borderRadius: BorderRadius.circular(14),
                                  border: Border.all(
                                    color: m.id == app.selectedModel
                                        ? c.accent
                                        : c.border,
                                  ),
                                ),
                                child: RadioListTile<String>(
                                  value: m.id,
                                  enabled: m.status != 'off',
                                  shape: RoundedRectangleBorder(
                                    borderRadius: BorderRadius.circular(14),
                                  ),
                                  title: Text(
                                    m.name,
                                    style: TextStyle(
                                      fontWeight: FontWeight.w700,
                                      color: c.text,
                                    ),
                                  ),
                                  subtitle: Text(
                                    '${modelInfo[m.id]?.title ?? m.tagline} — ${modelInfo[m.id]?.blurb ?? ''}',
                                    style: TextStyle(
                                      fontSize: 12.5,
                                      color: c.muted,
                                    ),
                                  ),
                                  secondary: CzBadge.forModel(
                                    m,
                                    app.plansEnabled,
                                  ),
                                ),
                              ),
                            ),
                          ),
                      ],
                    ),
                  ),
                ]),
                block('Server', [
                  ListTile(
                    contentPadding: EdgeInsets.zero,
                    title: Text(
                      'Status',
                      style: TextStyle(
                        fontWeight: FontWeight.w600,
                        color: c.text,
                      ),
                    ),
                    subtitle: Text(
                      h == null
                          ? "Can't reach the Ilma AI server."
                          : '${h.model} · ${h.detail}',
                      style: TextStyle(color: c.muted),
                    ),
                    trailing: CzBadge(statusText, color: statusColor),
                    onTap: app.refresh,
                  ),
                  ListTile(
                    contentPadding: EdgeInsets.zero,
                    title: Text(
                      'Server address',
                      style: TextStyle(
                        fontWeight: FontWeight.w600,
                        color: c.text,
                      ),
                    ),
                    subtitle: Text(
                      app.store.server,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(color: c.muted),
                    ),
                    trailing: Icon(Icons.edit_outlined, color: c.muted),
                    onTap: _editServer,
                  ),
                ]),
                block('Your data', [
                  Text(
                    'Chats are saved on this phone only.',
                    style: TextStyle(color: c.muted),
                  ),
                  const SizedBox(height: 12),
                  OutlinedButton.icon(
                    style: OutlinedButton.styleFrom(
                      foregroundColor: CzColors.err,
                      side: BorderSide(color: CzColors.err.withAlpha(120)),
                    ),
                    onPressed: app.chats.isEmpty ? null : _deleteAll,
                    icon: const Icon(Icons.delete_outline_rounded),
                    label: const Text('Delete all chats'),
                  ),
                ]),
                block('Help & About', [
                  for (final line in const [
                    'Chat — learn, ask anything, or build a small game and press Run to play it.',
                    'Code — describe a project; Ilma AI writes every file. Press Run project to try it.',
                    'Ilma AI runs on your own server with open-source models. No outside AI API is used.',
                  ])
                    Padding(
                      padding: const EdgeInsets.only(bottom: 8),
                      child: Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Padding(
                            padding: const EdgeInsets.only(top: 7),
                            child: Icon(
                              Icons.circle,
                              size: 6,
                              color: c.accentText,
                            ),
                          ),
                          const SizedBox(width: 10),
                          Expanded(
                            child: Text(
                              line,
                              style: TextStyle(color: c.muted, height: 1.45),
                            ),
                          ),
                        ],
                      ),
                    ),
                  Text(
                    'Ilma AI · app v0.3',
                    style: TextStyle(color: c.faint, fontSize: 12),
                  ),
                ]),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
