const PROMPTS = [
  {
    label: 'Capital of France',
    prompt: 'The capital of France is',
    hint: 'Late layers laser-focus on "France"',
  },
  {
    label: 'Coreference',
    prompt: 'She opened the door and found her keys. She picked them up and',
    hint: 'Watch "them" attend back to "keys"',
  },
  {
    label: 'Subject tracking',
    prompt: 'The lawyer argued that the doctor was wrong because',
    hint: 'Subject tracking across a long span',
  },
  {
    label: 'Fibonacci',
    prompt: '1, 1, 2, 3, 5, 8,',
    hint: 'Watch it count back through the sequence',
  },
]

export default function PromptLibrary({ onSelect }) {
  return (
    <div>
      <div className="text-xs text-zinc-400 mb-2 font-medium uppercase tracking-wider">Example Prompts</div>
      <div className="space-y-1.5">
        {PROMPTS.map((p) => (
          <button
            key={p.label}
            onClick={() => onSelect?.(p.prompt)}
            className="w-full text-left px-3 py-2 rounded bg-zinc-800/50 border border-zinc-700/50 hover:bg-zinc-800 hover:border-zinc-600 transition-all group"
          >
            <div className="text-sm text-zinc-200 font-medium group-hover:text-white transition-colors">
              {p.label}
            </div>
            <div className="text-xs text-zinc-500 mt-0.5 truncate group-hover:text-zinc-400">
              {p.hint}
            </div>
          </button>
        ))}
      </div>
    </div>
  )
}
