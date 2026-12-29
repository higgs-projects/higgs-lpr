import SwiftUI

struct RuleSettings: View {
    private struct Field: Identifiable {
        let id, group, title, unit, floor: String
        let initial, low, high, gap: Int

        init(_ row: [String: Any]) {
            // Generated native schema only. Never decode a user-supplied field definition.
            id = row["key"] as! String
            group = row["group"] as! String
            title = row["title"] as! String
            unit = row["unit"] as! String
            floor = row["floor"] as! String
            initial = row["initial"] as! Int
            low = row["low"] as! Int
            high = row["high"] as! Int
            gap = row["gap"] as! Int
        }

        func display(_ value: Int) -> String {
            unit == "x10" ? String(format: "%.1f", Double(value) / 10) : "\(value)\(unit)"
        }
    }

    private static let key = "inference.rules.v1"
    private static let fields: [Field] = {
        let all = PLScanner.ruleFields().map(Field.init)
#if os(macOS)
        return all.filter { $0.id != "hdScan" }
#else
        return all
#endif
    }()
    private static let groups = fields.map(\.group).reduce(into: [String]()) { names, group in
        if names.last != group { names.append(group) }
    }
    private static let defaults = Dictionary(uniqueKeysWithValues: fields.map { ($0.id, $0.initial) })
    private static func conflict(_ data: [String: Int]) -> String? {
        for field in fields where !field.floor.isEmpty {
            guard let floor = fields.first(where: { $0.id == field.floor }) else { continue }
            let value = data[field.id] ?? field.initial
            let bound = data[floor.id] ?? floor.initial
            if value < bound + field.gap {
                return "请调高「\(field.title)」或调低「\(floor.title)」"
            }
        }
        return nil
    }
    static func validated(_ saved: [String: Int]) -> [String: Int] {
        var result = defaults
        for field in fields {
            if let value = saved[field.id], (field.low...field.high).contains(value) {
                result[field.id] = value
            }
        }
        return conflict(result) == nil ? result : defaults
    }
    private static func load() -> [String: Int] {
        validated(UserDefaults.standard.dictionary(forKey: key) as? [String: Int] ?? [:])
    }
    static func values() -> [String: NSNumber] { load().mapValues { NSNumber(value: $0) } }

    @State private var draft = load()
    @Environment(\.dismiss) private var dismiss

    @ViewBuilder private func control(_ field: Field) -> some View {
        let value = Binding(get: { draft[field.id] ?? field.initial }, set: { draft[field.id] = $0 })
        if field.unit == "bool" {
            Toggle(field.title, isOn: Binding(get: { value.wrappedValue == 1 },
                                              set: { value.wrappedValue = $0 ? 1 : 0 }))
        } else {
            Stepper(value: value, in: field.low...field.high) {
                HStack {
                    Text(field.title)
                    Spacer()
                    Text(field.display(value.wrappedValue)).monospacedDigit().foregroundStyle(.secondary)
                }
            }
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Button("取消") { dismiss() }.keyboardShortcut(.cancelAction)
                Spacer()
                Text("识别设置").font(.headline)
                Spacer()
                Button("保存") {
                    UserDefaults.standard.set(draft, forKey: Self.key)
                    dismiss()
                }.keyboardShortcut(.defaultAction).disabled(Self.conflict(draft) != nil)
            }.padding()
            Divider()
            Form {
                Section {
                    Text("本机所有模型共用。保存后从下一次扫描或新图片生效，已识别的照片和手动修正保持不变。降低阈值可能增加误识别。")
                        .foregroundStyle(.secondary).font(.callout)
                    Button("恢复默认值") { draft = Self.defaults }
                        .disabled(draft == Self.defaults)
                }
                ForEach(Self.groups, id: \.self) { group in
                    Section(group) {
                        ForEach(Self.fields.filter { $0.group == group }) { field in control(field) }
                    }
                }
            }.formStyle(.grouped)
            if let warning = Self.conflict(draft) {
                Text(warning).foregroundStyle(.orange).font(.callout).padding()
            }
        }
#if os(macOS)
        .frame(width: 520, height: 610)
#endif
    }
}
