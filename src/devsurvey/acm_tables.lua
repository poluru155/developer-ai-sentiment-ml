-- Pandoc filter: turn tables into plain `table` floats with a `tabular` (longtable cannot be used in two columns).
local function render(blocks)
  local s = pandoc.write(pandoc.Pandoc(blocks), 'latex')
  return (s:gsub('%s+$', ''))
end

local function row(r)
  local cells = {}
  for _, c in ipairs(r.cells) do cells[#cells + 1] = render(c.contents) end
  return table.concat(cells, ' & ') .. ' \\\\'
end

function Table(tbl)
  local n = #tbl.colspecs
  local widths, total = {}, 0
  for i, cs in ipairs(tbl.colspecs) do
    local w = cs[2]
    if type(w) ~= 'number' or w == 0 then w = 1 / n end
    widths[i] = math.max(w, i == 1 and 0.22 or 0.12)  -- floor so short labels such as HistGradientBoosting do not overflow
    total = total + widths[i]
  end
  local spec = {}
  for i = 1, n do
    spec[#spec + 1] = string.format('>{\\raggedright\\arraybackslash}p{%.3f\\linewidth}', widths[i] / total * 0.94)
  end
  local out = { '\\begin{table}[t]', '\\centering', '\\footnotesize', '\\setlength{\\tabcolsep}{2pt}' }
  if #tbl.caption.long > 0 then out[#out + 1] = '\\caption{' .. render(tbl.caption.long) .. '}' end
  out[#out + 1] = '\\begin{tabular}{' .. table.concat(spec) .. '}'
  out[#out + 1] = '\\toprule'
  for _, r in ipairs(tbl.head.rows) do out[#out + 1] = row(r) end
  out[#out + 1] = '\\midrule'
  for _, body in ipairs(tbl.bodies) do
    for _, r in ipairs(body.body) do out[#out + 1] = row(r) end
  end
  out[#out + 1] = '\\bottomrule'
  out[#out + 1] = '\\end{tabular}'
  out[#out + 1] = '\\end{table}'
  return pandoc.RawBlock('latex', table.concat(out, '\n'))
end
